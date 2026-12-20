from __future__ import annotations

import re

from .prompts import INTENT_PROMPT, TASK1_REWRITE_PROMPT, TASK3_REWRITE_PROMPT


INVALID_SMILES_QUERY = (
    "The provided image is not clear enough to predict the SMILES or no valid SMILES is provided in the user query. "
    "Please provide a more clear molecular image or directly type the valid SMILES in the text box\n"
    "SMILES:None\nImage URL:None"
)


class QueryPreparer:
    def __init__(self, model, settings):
        self.model = model
        self.settings = settings

    def recognize_intent(self, user_query: str) -> str:
        response = self.model.invoke([
            ("system", INTENT_PROMPT),
            ("human", user_query),
        ])
        return response.content

    def prepare(self, user_content) -> str:
        txt_query, img_data = self._split_content(user_content)

        if img_data:
            from .chemistry.molecule_io import (
                canonicalize_smiles,
                predict_smiles_from_image,
            )

            smiles, conf = predict_smiles_from_image(img_data)
            smiles = canonicalize_smiles(smiles)
            smiles_prompt = (
                f"The SMILES of molecule in the image is {smiles}"
                if conf > 0.75 and smiles
                else "The provided image is not clear enough to predict the SMILES"
            )
            txt_query = txt_query + "\n" + smiles_prompt

        raw_intent = str(self.recognize_intent(txt_query) or "").strip()
        match = re.search(r"[1234]", raw_intent)
        task_type = match.group(0) if match else "4"

        if task_type == "1":
            return "Task1: Retrosynthetic planning and analysis\n" + self._prepare_task_query(
                img_data, txt_query, TASK1_REWRITE_PROMPT
            )
        if task_type == "2":
            return "Task2: Chemical reaction retrieval\n" + self._normalize_task2_query(txt_query)
        if task_type == "3":
            return "Task3: Analogue compound route retrieval\n" + self._prepare_task_query(
                img_data, txt_query, TASK3_REWRITE_PROMPT
            )
        return "Task4: Other organic chemistry knowledge Q&A\n" + txt_query

    def _split_content(self, user_content) -> tuple[str, str | None]:
        txt_query = ""
        img_data = None
        if isinstance(user_content, list):
            for item in user_content:
                if item.get("type") == "image_url":
                    img_data = item.get("image_url", {}).get("url")
                elif item.get("type") == "text":
                    txt_query = item.get("text", "")
        else:
            txt_query = user_content
        return txt_query, img_data

    def _prepare_task_query(self, img_b64: str | None, user_query: str, prompt: str) -> str:
        from .chemistry.molecule_io import (
            extract_smiles,
            response_session_id,
            save_smiles_image,
            save_uploaded_image,
        )

        response = self.model.invoke([
            ("system", prompt),
            ("human", user_query),
        ])
        content = response.content
        smiles = extract_smiles(content)
        session_id = response_session_id(response)

        if smiles:
            image_url = save_smiles_image(smiles, self.settings, session_id)
            if image_url:
                return content + "\n" + f"Image URL:{image_url}"
            return INVALID_SMILES_QUERY

        if img_b64:
            image_url = save_uploaded_image(img_b64, self.settings, session_id)
            return content + "\n" + f"Image URL:{image_url}"

        return content

    def _normalize_task2_query(self, txt_query: str) -> str:
        txt_query = self._split_legacy_trailing_reaction_id(txt_query)
        reaction_ids = self._extract_requested_reaction_ids(txt_query)

        target_ids = "ALL" if reaction_ids is None else str(reaction_ids)
        # Keep the original user content intact, but add a deterministic target
        # line for the tool-calling model. This prevents route-embedded
        # "Reaction ID:" labels from being mistaken for user-selected IDs.
        return (
            txt_query
            + "\n\nTarget Reaction IDs: "
            + target_ids
            + "\nIf Target Reaction IDs is a list, call retrieve_similar_reactions with exactly those IDs. "
            + "If it is ALL, use every Reaction ID present in the route."
        )

    def _split_legacy_trailing_reaction_id(self, txt_query: str) -> str:
        lines = txt_query.splitlines()
        last_line = ""
        last_line_index = -1
        for idx in range(len(lines) - 1, -1, -1):
            if lines[idx]:
                last_line = lines[idx]
                last_line_index = idx
                break

        if last_line and "Compound ID" in last_line:
            retrieved_id = last_line.split(".")[-1]
            last_dot_index = last_line.rfind(".")
            if last_dot_index != -1:
                new_last_line = last_line[:last_dot_index]
                lines[last_line_index] = new_last_line + ".\n" + retrieved_id
                txt_query = "\n".join(lines)
        return txt_query

    def _extract_requested_reaction_ids(self, txt_query: str) -> list[int] | None:
        request_text = self._task2_request_text_without_route_lines(txt_query)

        # English labels and their legacy Chinese equivalents.
        reaction = r"(?:reaction|rxn|\u53cd\u5e94)"
        identifier = r"(?:ids?|numbers?|\u7f16\u53f7)"
        action = (
            r"(?:specify|select|retrieve|search|find|target|"
            r"\u6307\u5b9a|\u9009\u62e9|\u68c0\u7d22|\u67e5\u627e)"
        )
        assignment = r"(?:is|are|\u4e3a|\u662f|:|\uff1a|=|#)?"
        id_list = r"[0-9](?:[0-9,\s/\uFF0C\u3001\u548C-]|and)*"
        selection = rf"{identifier}\s*{assignment}\s*({id_list})"
        id_patterns = [
            rf"{reaction}\s*{selection}",
            rf"{action}[^\n]{{0,40}}?{selection}",
        ]
        for pattern in id_patterns:
            match = re.search(pattern, request_text, re.IGNORECASE)
            if match:
                return self._unique_ints(match.group(1))

        if re.search(r"\b(?:all|each|every)\b|\u5168\u90e8|\u6240\u6709|\u6bcf\u4e2a", request_text, re.IGNORECASE):
            return None

        last_non_empty = ""
        for line in reversed(request_text.splitlines()):
            if line.strip():
                last_non_empty = line.strip()
                break
        if re.fullmatch(id_list, last_non_empty, re.IGNORECASE):
            return self._unique_ints(last_non_empty)
        return None

    def _task2_request_text_without_route_lines(self, txt_query: str) -> str:
        kept_lines = []
        for line in txt_query.splitlines():
            # Route strings contain one "Reaction ID:" per reaction; those are
            # available IDs, not necessarily the user's selected retrieval IDs.
            if re.match(r"\s*Compound ID:\s*\d+\s*,", line):
                continue
            kept_lines.append(line)
        return "\n".join(kept_lines)

    def _unique_ints(self, raw_ids: str) -> list[int]:
        seen = set()
        ids = []
        for raw_id in re.findall(r"\d+", raw_ids):
            rxn_id = int(raw_id)
            if rxn_id not in seen:
                seen.add(rxn_id)
                ids.append(rxn_id)
        return ids
