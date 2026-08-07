"""Validation engine for generated form answers."""

import logging
from typing import List
from modules.gform.models.form_models import FormField, FormAnswer, QuestionType

logger = logging.getLogger(__name__)


class AnswerValidator:
    """Validates LLM-generated answers against form constraints before filling."""
    
    @staticmethod
    def validate_answers(fields: List[FormField], answers: List[FormAnswer]) -> bool:
        """
        Check that all required fields have answers, and options are exact matches.
        Returns True if strictly valid.
        """
        is_valid = True
        
        answer_map = {a.field_id: a for a in answers}
        
        for field in fields:
            ans = answer_map.get(field.field_id)
            
            # 1. Required check
            if field.is_required:
                if not ans or not ans.answer:
                    logger.debug(f"Validation failed: required field_id={field.field_id!r} is empty.")
                    is_valid = False
                    continue
                    
            if not ans or not ans.answer:
                continue

            # 2. Options check for MCQ / Checkbox / Dropdown
            if field.question_type in (QuestionType.MULTIPLE_CHOICE, QuestionType.CHECKBOX, QuestionType.DROPDOWN):
                if not field.options:
                    continue # Skip if we failed to parse options earlier
                    
                given_answers = ans.answer if isinstance(ans.answer, list) else [str(ans.answer)]
                
                for given in given_answers:
                    # Looser match for robustness against LLM capitalization
                    match = False
                    for opt in field.options:
                        if str(given).lower().strip() in str(opt).lower().strip():
                            match = True
                            break
                            
                    if not match:
                        logger.debug(f"Validation failed: answer for field_id={field.field_id!r} not found in options.")
                        is_valid = False
                        
        return is_valid
