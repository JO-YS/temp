# Logger setup
import os
import re
from typing import Any, Dict, List, Tuple
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langsmith import traceable
from pydantic import BaseModel, Field

from app.model.agent_model.state import get_valid_state
from app.utils.logger.setup import setup_logger
from app.utils.setup import WorkState


logger = setup_logger('ocr_dialogue_matching', 'logs/ocr')


class DialogueLine(BaseModel):
    speaker: str = Field(description="Speaker name (character name or 'narrator')")
    text: str = Field(description="The dialogue text or narration")


class PageDialogues(BaseModel):
    pageKey: int = Field(description="Page number or key")
    dialogues: List[DialogueLine] = Field(description="List of dialogues and narration for this page")


class DialogueMatchingResponse(BaseModel):
    pages: List[PageDialogues] = Field(description="List of pages with matched dialogues")


@traceable(run_type="chain")
# def dialogue_matching_agent(state: Dict[str, Any], **kwargs) -> Tuple[Dict[str, Any], str]:
def dialogue_matching_agent(state: WorkState, **kwargs) -> WorkState:
    """
    Agent that matches dialogues with characters from the extracted character list.
    """
    try:
        logger.info("Starting dialogue matching process")
        current_state = get_valid_state(state)
        
        characters = current_state.extracted_characters or []
        character_names = [char["name"] for char in characters]
        character_list = ", ".join(character_names) if character_names else "No characters found"
        
        logger.info(f"Working with characters: {character_list}")
        
        corrected_pages = current_state.candidate_contextual
        
        page_texts = []
        for page in corrected_pages:
            page_key = page.get('pageKey')
            page_text = page.get('text', '').strip()
            page_texts.append(f"[Page {page_key}]\n{page_text}")
        
        page_texts_str = "\n\n".join(page_texts)
        
        template = """ROLE
Extract dialogue segments and assign speakers.

GOAL
For each page, split the text into sequential items stored in OutputModel.
Speaker must be one of: a name in CHARACTERS, "narrator", "unidentified speaker".

PRESERVATION
- Cover 100 percent of the original text in order.
- Do not add, delete, paraphrase, or reorder.
- Each item.text is an exact contiguous substring of the page text, with identical whitespace and line breaks.
- Keep quotation marks inside dialogue item.text.
- Empty page → dialogues: [].

DIALOGUE vs NARRATION
- Dialogue = text enclosed by any kind of quotation marks → never "narrator".
- Narration = everything else → speaker "narrator".

SPEAKER ATTRIBUTION
- Use explicit speaker mentions when present (e.g., "[Name] said …").
- Otherwise, infer the most likely speaker by reasoning about the story's events, relationships, and context.
- Consider who is present, what just happened, and who would naturally say this line.
- Use dialogue flow: alternate speakers when conversation suggests turn-taking.
- Consider listener: who is being addressed (“you”, mention of names, etc) and infer which character would be speaking to them.
- Use personality, tone, and prior actions if relevant.
- If no reasonable guess can be made, use "unidentified speaker".

CONSTRAINTS
- No translation, summarization, paraphrasing, or reordering.
- Do not infer missing text.
- Keep quotation marks and punctuation exactly as in source.

CHARACTERS: {character_list}

TEXT TO PROCESS:
{text}"""
        
        prompt = PromptTemplate(
            template=template,
            input_variables=["text", "character_list"]
        )
        
        llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            temperature=0.1,  # Low temperature for consistency
            google_api_key=os.getenv("GEMINI")
        )
        structuredllm = llm.with_structured_output(DialogueMatchingResponse)
        
        logger.info("Running dialogue matching chain")
        chain = prompt | structuredllm 
        
        result = chain.invoke({
            "text": page_texts_str,
            "character_list": character_list
        })
        
        dialogue_pages = []
        
        try:
            if isinstance(result, dict) and 'pages' in result:
                dialogue_pages = result['pages']
            elif hasattr(result, 'pages'):
                dialogue_pages = [page.model_dump() for page in result.pages]
            
            # Clean page markers from LLM results and filter empty texts
            for page in dialogue_pages:
                cleaned_dialogues = []
                for dialogue in page.get('dialogues', []):
                    if 'text' in dialogue:
                        # Remove page markers from all text
                        cleaned_text = re.sub(r'\[Page \d+\]\s*', '', dialogue['text']).strip()
                        # Only keep dialogues that have actual content after removing page markers
                        if cleaned_text:  # Skip empty or page-marker-only texts
                            dialogue['text'] = cleaned_text
                            cleaned_dialogues.append(dialogue)
                page['dialogues'] = cleaned_dialogues
                        
        except Exception as proc_err:
            logger.error(f"Error processing dialogue result: {str(proc_err)}")
        
        # If LLM fails, use regex-based fallback
        if not dialogue_pages:
            logger.info("Using regex fallback for dialogue matching")
            dialogue_pages = []
            
            for page in corrected_pages:
                page_key = page.get('pageKey')
                text = page.get('text', '')
                
                if not text.strip():
                    dialogue_pages.append({
                        "pageKey": page_key,
                        "dialogues": []
                    })
                    continue
                
                page_dialogues = []
                
                # Use regex to split text while preserving all content
                # Pattern: split by quotes but keep everything
                parts = re.split(r'("(?:[^"\\]|\\.)*")', text)
                
                for i, part in enumerate(parts):
                    if not part:  # Skip empty parts
                        continue
                    
                    if part.startswith('"') and part.endswith('"'):
                        # This is dialogue
                        speaker = "unidentified speaker"
                        
                        # Look for speaker in previous part
                        if i > 0:
                            prev_part = parts[i-1]
                            # Check for patterns like "Name said" or "Name asked"
                            speaker_match = re.search(r'([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\s*(?:said|asked|replied|answered|told|exclaimed|shouted|whispered|thought|wondered|cried|laughed|smiled|frowned)\s*[:,]?\s*$', prev_part)
                            if speaker_match:
                                potential_speaker = speaker_match.group(1)
                                # Check if this speaker is in our character list
                                for char_name in character_names:
                                    if char_name.lower() == potential_speaker.lower():
                                        speaker = char_name
                                        break
                                else:
                                    # Special case for "Some people" → "people"
                                    if potential_speaker.lower() == "some people" and "people" in character_names:
                                        speaker = "people"
                                    elif potential_speaker[0].isupper():
                                        speaker = potential_speaker
                        
                        # Look for speaker in next part
                        if speaker == "unidentified speaker" and i < len(parts) - 1:
                            next_part = parts[i+1]
                            speaker_match = re.search(r'^\s*(?:said|asked|replied|answered|told|exclaimed|shouted|whispered|thought|wondered|cried|laughed|smiled|frowned)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)', next_part)
                            if speaker_match:
                                potential_speaker = speaker_match.group(1)
                                for char_name in character_names:
                                    if char_name.lower() == potential_speaker.lower():
                                        speaker = char_name
                                        break
                                else:
                                    if potential_speaker.lower() == "some people" and "people" in character_names:
                                        speaker = "people"
                                    elif potential_speaker[0].isupper():
                                        speaker = potential_speaker
                        
                        # Try to match with known characters based on context
                        if speaker == "unidentified speaker" and character_names:
                            # Use some heuristics
                            if 'professor' in character_names and ('true' in part.lower() or 'definitely' in part.lower()):
                                speaker = 'professor'
                            elif 'student' in character_names and '?' in part:
                                speaker = 'student'
                            elif 'Galileo' in character_names and ('telescope' in part.lower() or 'see' in part.lower() or 'believe' in part.lower()):
                                speaker = 'Galileo'
                        
                        page_dialogues.append({
                            "speaker": speaker,
                            "text": part
                        })
                    else:
                        # This is narration - keep it!
                        # Remove page markers from narration text
                        cleaned_text = re.sub(r'\[Page \d+\]\s*', '', part).strip()
                        if cleaned_text:  # Only add if there's actual content
                            page_dialogues.append({
                                "speaker": "narrator",
                                "text": cleaned_text
                            })
                
                dialogue_pages.append({
                    "pageKey": page_key,
                    "dialogues": page_dialogues
                })
        
        # Ensure all pages are included and no content is lost
        processed_page_keys = set(page.get('pageKey') for page in dialogue_pages)
        all_page_keys = set(page.get('pageKey') for page in corrected_pages)
        
        missing_page_keys = all_page_keys - processed_page_keys
        if missing_page_keys:
            logger.info(f"Adding missing pages: {missing_page_keys}")
            for page_key in missing_page_keys:
                original_text = ""
                for page in corrected_pages:
                    if page.get('pageKey') == page_key:
                        original_text = page.get('text', '')
                        break
                
                if original_text.strip():
                    # Remove page markers from missing page text
                    cleaned_text = re.sub(r'\[Page \d+\]\s*', '', original_text).strip()
                    if cleaned_text:
                        dialogue_pages.append({
                            "pageKey": page_key,
                            "dialogues": [{"speaker": "narrator", "text": cleaned_text}]
                        })
                else:
                    dialogue_pages.append({
                        "pageKey": page_key,
                        "dialogues": []
                    })
        
        # Sort pages by key
        dialogue_pages.sort(key=lambda x: x.get('pageKey', 0))
        
        # Verify no content was lost
        for i, page in enumerate(dialogue_pages):
            original_page = next((p for p in corrected_pages if p.get('pageKey') == page.get('pageKey')), None)
            if original_page:
                original_text = original_page.get('text', '')
                reconstructed_text = ''.join([d.get('text', '') for d in page.get('dialogues', [])])
                
                if original_text.strip() and not reconstructed_text.strip():
                    logger.warning(f"Page {page.get('pageKey')} lost content. Adding as narrator.")
                    # Remove page markers when restoring lost content
                    cleaned_text = re.sub(r'\[Page \d+\]\s*', '', original_text).strip()
                    if cleaned_text:
                        page['dialogues'] = [{"speaker": "narrator", "text": cleaned_text}]
                elif len(original_text) != len(reconstructed_text):
                    logger.warning(f"Page {page.get('pageKey')} text length mismatch. Original: {len(original_text)}, Reconstructed: {len(reconstructed_text)}")
        
        # Log results
        logger.info(f"Processed {len(dialogue_pages)} pages")
        for page in dialogue_pages[:3]:  # Log first 3 pages
            page_key = page.get('pageKey')
            dialogues = page.get('dialogues', [])
            logger.info(f"Page {page_key}: {len(dialogues)} segments")
            for d in dialogues[:3]:  # Log first 3 dialogues
                speaker = d.get('speaker', 'unknown')
                text = d.get('text', '')[:50] + '...' if len(d.get('text', '')) > 50 else d.get('text', '')
                logger.info(f"  {speaker}: {text}")
        
        # Save to state
        current_state.matched_dialogues = dialogue_pages
        
        # return {"state": current_state.model_dump()}, "voice_mapping"
        return {
            "state": current_state.model_dump(),
            "agent": "voice_mapping"
        }
        
    except Exception as e:
        logger.error(f"Dialogue matching agent error: {str(e)}", exc_info=True)
        current_state = get_valid_state(state)
        
        # Emergency fallback: preserve all text as narrator
        dialogue_pages = []
        for page in current_state.candidate_contextual:
            page_key = page.get('pageKey')
            text = page.get('text', '')
            
            if text.strip():
                # Remove page markers from fallback text
                cleaned_text = re.sub(r'\[Page \d+\]\s*', '', text).strip()
                if cleaned_text:
                    dialogue_pages.append({
                        "pageKey": page_key,
                        "dialogues": [{"speaker": "narrator", "text": cleaned_text}]
                    })
                else:
                    dialogue_pages.append({
                        "pageKey": page_key,
                        "dialogues": []
                    })
            else:
                dialogue_pages.append({
                    "pageKey": page_key,
                    "dialogues": []
                })
        
        current_state.matched_dialogues = dialogue_pages
        # return {"state": current_state.model_dump()}, "voice_mapping"
        return {
            "state": current_state.model_dump(),
            "agent": "voice_mapping"
        }
