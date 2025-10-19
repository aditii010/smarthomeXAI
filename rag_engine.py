# rag_engine.py
# --- MODIFIED: Added habit-based RAG functionality for routine detection and suggestions ---
import os
import re
import json
from datetime import datetime, timedelta
from typing import Optional, Dict, List
from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS
from langchain.text_splitter import CharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain.chains import RetrievalQA

class RAGEngine:
    """
    Enhanced RAG engine with habit-based context retrieval:
    - Standard knowledge base queries
    - User habit pattern detection and suggestions  
    - Routine change detection and preference updates
    """

    DEVICE_CONTROL_KEYWORDS = [
        "turn on", "turn off", "lock", "unlock", "dim",
        "set thermostat", "lights", "door", "thermostat",
        "temperature", "status", "alarm", "humidifier",
        "kitchen", "bedroom", "living room"
    ]

    EXPLANATION_KEYWORDS = [
        "why", "reason", "explain", "show me why", "give me the reasoning"
    ]

    def __init__(self, kb_path: str = "knowledge.txt", habit_db_path: str = "added_habit_db.json"):
        self.kb_path = kb_path
        self.habit_db_path = habit_db_path
        self.qa_chain = self._load_qa_chain() if os.path.exists(kb_path) else None
        # --- MODIFIED: Load habit database ---
        self.habit_db = self._load_habit_db()

    def _load_qa_chain(self):
        """Load traditional RAG chain for knowledge base queries."""
        if not os.path.exists(self.kb_path):
            print(f"[RAG] Warning: Knowledge base not found: {self.kb_path}")
            return None

        try:
            # Load and split documents
            loader = TextLoader(self.kb_path)
            documents = loader.load()
            splitter = CharacterTextSplitter(chunk_size=800, chunk_overlap=200)
            split_docs = splitter.split_documents(documents)

            # Vectorstore + embeddings
            embeddings = OllamaEmbeddings(model="nomic-embed-text")
            vectorstore = FAISS.from_documents(split_docs, embeddings)

            retriever = vectorstore.as_retriever(search_kwargs={"k": 5})
            llm = OllamaLLM(model="gemma:2b")
            return RetrievalQA.from_chain_type(llm=llm, retriever=retriever)
        except Exception as e:
            print(f"[RAG] Error loading QA chain: {e}")
            return None

    # --- MODIFIED: Habit database management ---
    def _load_habit_db(self) -> Dict:
        """Load user habit database from JSON file."""
        if not os.path.exists(self.habit_db_path):
            print(f"[RAG] Creating new habit database at {self.habit_db_path}")
            default_db = {
                "_metadata": {"version": "1.0", "created": datetime.now().isoformat()},
                "users": {"default_user": {"habits": [], "preferences": {}, "deviations": []}},
                "global_patterns": {}
            }
            self._save_habit_db(default_db)
            return default_db
            
        try:
            with open(self.habit_db_path, 'r') as f:
                return json.load(f)
        except json.JSONDecodeError as e:
            print(f"[RAG] Error loading habit DB: {e}. Using empty database.")
            return {"users": {"default_user": {"habits": [], "preferences": {}, "deviations": []}}}

    def _save_habit_db(self, habit_data: Dict):
        """Save habit database to JSON file."""
        try:
            with open(self.habit_db_path, 'w') as f:
                json.dump(habit_data, f, indent=2)
        except Exception as e:
            print(f"[RAG] Error saving habit DB: {e}")

    def habit_rag_retriever(self, user_id: str = "default_user", 
                          current_time: str = None, 
                          candidate_action: str = "", 
                          context: Dict = None) -> Dict:
        """
        Retrieve habit-based context and suggestions for current action.
        Returns: {
            "context": "habit context snippet",
            "suggestion": "recommendation text", 
            "deviation_detected": bool,
            "confirmation_needed": bool
        }
        """
        if current_time is None:
            current_time = datetime.now().strftime("%H:%M")
            
        current_hour_min = datetime.strptime(current_time, "%H:%M").time()
        user_data = self.habit_db.get("users", {}).get(user_id, {"habits": [], "preferences": {}})
        
        # --- MODIFIED: Find relevant habits based on time and action ---
        relevant_habits = []
        for habit in user_data.get("habits", []):
            habit_context = habit.get("context", {})
            time_range = habit_context.get("time_range", [])
            
            if len(time_range) == 2:
                start_time = datetime.strptime(time_range[0], "%H:%M").time()
                end_time = datetime.strptime(time_range[1], "%H:%M").time()
                
                # Check if current time falls within habit time range
                if start_time <= current_hour_min <= end_time:
                    # Check action similarity
                    if self._action_matches_habit(candidate_action, habit.get("activity", "")):
                        relevant_habits.append(habit)

        # --- MODIFIED: Detect deviations and generate suggestions ---
        deviation_detected = False
        confirmation_needed = False
        suggestion = ""
        context_text = ""

        if relevant_habits:
            strongest_habit = max(relevant_habits, key=lambda h: h.get("strength", 0))
            expected_action = strongest_habit.get("activity", "")
            
            # Check for deviation
            if not self._action_matches_habit(candidate_action, expected_action):
                deviation_detected = True
                confirmation_needed = True
                suggestion = f"You usually {expected_action.replace('_', ' ')} at {current_time}. You're doing '{candidate_action}' instead — update preference?"
                
                # Log deviation
                self._log_deviation(user_id, strongest_habit["habit_id"], candidate_action, suggestion)
            else:
                # Reinforce existing habit
                context_text = f"This aligns with your usual {strongest_habit.get('description', 'routine')} (strength: {strongest_habit.get('strength', 0):.2f})"
                
        else:
            # No relevant habits found - potential new routine
            context_text = f"New activity at {current_time}: {candidate_action}"

        return {
            "context": context_text,
            "suggestion": suggestion,
            "deviation_detected": deviation_detected, 
            "confirmation_needed": confirmation_needed,
            "relevant_habits": relevant_habits
        }

    def _action_matches_habit(self, candidate_action: str, habit_action: str) -> bool:
        """Check if candidate action matches expected habit action."""
        candidate = candidate_action.lower().replace(" ", "_")
        habit = habit_action.lower().replace(" ", "_")
        
        # Exact match
        if candidate == habit:
            return True
            
        # Partial matches for similar actions
        if "tv" in candidate and "tv" in habit:
            return True
        if "light" in candidate and "light" in habit:
            return True
        if "coffee" in candidate and "coffee" in habit:
            return True
            
        return False

    def _log_deviation(self, user_id: str, habit_id: str, actual_action: str, suggestion: str):
        """Log detected deviation for future analysis."""
        user_data = self.habit_db["users"].get(user_id, {})
        if "deviations" not in user_data:
            user_data["deviations"] = []
            
        deviation = {
            "date": datetime.now().isoformat(),
            "expected_habit": habit_id,
            "actual_action": actual_action,
            "handled": False,
            "suggestion_made": suggestion
        }
        
        user_data["deviations"].append(deviation)
        self._save_habit_db(self.habit_db)

    def update_habit_preference(self, user_id: str, old_action: str, new_action: str, confirmed: bool):
        """
        Update user preferences based on confirmed deviations.
        Called when user confirms a routine change.
        """
        if not confirmed:
            return False
            
        user_data = self.habit_db["users"].get(user_id, {})
        current_time = datetime.now().strftime("%H:%M")
        
        # Find the habit to update
        for habit in user_data.get("habits", []):
            if self._action_matches_habit(old_action, habit.get("activity", "")):
                # Update habit activity
                habit["activity"] = new_action
                habit["context"]["last_seen"] = datetime.now().isoformat()
                habit["strength"] = max(0.5, habit.get("strength", 0.5))  # Reset strength
                print(f"[RAG] Updated habit: {old_action} → {new_action}")
                break
        else:
            # Create new habit
            new_habit = {
                "habit_id": f"custom_{len(user_data.get('habits', []))}",
                "activity": new_action,
                "context": {
                    "time_range": [current_time, current_time],
                    "frequency": 0.5,
                    "last_seen": datetime.now().isoformat()
                },
                "description": f"Custom routine: {new_action}",
                "strength": 0.5
            }
            user_data.setdefault("habits", []).append(new_habit)
            print(f"[RAG] Created new habit: {new_action}")

        self._save_habit_db(self.habit_db)
        return True

    def query(self, query_text: str, user_context: Dict = None) -> str:
        """
        Enhanced query method that combines traditional RAG with habit-based insights.
        """
        # --- MODIFIED: Add habit context to queries ---
        habit_context = ""
        if user_context:
            current_time = user_context.get("timestamp", datetime.now().strftime("%H:%M"))
            candidate_action = user_context.get("action", "")
            
            if candidate_action:
                habit_result = self.habit_rag_retriever(
                    current_time=current_time,
                    candidate_action=candidate_action,
                    context=user_context
                )
                habit_context = habit_result.get("context", "")

        processed_query = self._preprocess_query(query_text, habit_context)

        # Traditional RAG query if available
        if self.qa_chain:
            try:
                response = self.qa_chain.invoke({"query": processed_query})
                base_response = response.get("result", "")
            except Exception as e:
                base_response = f"Error during RAG query: {str(e)}"
        else:
            base_response = "Knowledge base not available."

        # Combine with habit insights
        if habit_context:
            combined_response = f"{base_response}\n\n💡 Habit Insight: {habit_context}"
        else:
            combined_response = base_response

        return self._postprocess_response(combined_response)

    def _preprocess_query(self, query_text: str, habit_context: str = "") -> str:
        """Add context hints including habit information."""
        lower_text = query_text.lower()
        
        # Add habit context if available
        context_prefix = f"[Habit Context: {habit_context}] " if habit_context else ""

        # Device control hint
        if any(kw in lower_text for kw in self.DEVICE_CONTROL_KEYWORDS):
            if any(kw in lower_text for kw in self.EXPLANATION_KEYWORDS):
                return f"{context_prefix}Explain smart home action: {query_text}"
            return f"{context_prefix}Smart Home Device Question: {query_text}"

        # General knowledge query
        if any(kw in lower_text for kw in self.EXPLANATION_KEYWORDS):
            return f"{context_prefix}Explain: {query_text}"

        return f"{context_prefix}{query_text}"

    def _postprocess_response(self, response: Optional[str]) -> str:
        """Clean response for assistant-friendly output."""
        if not response:
            return "I'm not sure about that. Could you rephrase?"

        text = str(response).strip()
        # Remove verbose AI-style prefixes
        text = re.sub(r"^(As an AI[^\n]*\n?|Sure,|Okay,|Ok,)\s*", "", text, flags=re.IGNORECASE)

        # Limit length to 500 chars while preserving full sentences
        if len(text) > 500:
            snippet = text[:500]
            if "." in snippet:
                snippet = snippet.rsplit(".", 1)[0] + "."
            text = snippet

        # Clean extra spaces/lines
        return re.sub(r"\s+\n", "\n", text).strip()