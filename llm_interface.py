# llm_interface.py - ENHANCED VERSION WITH RICH XAI

import subprocess
import json
import re
import sys
import os
from typing import Dict, List, Optional, Tuple

# -------------------
# Enhanced Command Normalization
# -------------------
def normalize_command(cmd: Dict) -> Dict:
    """Enhanced command normalization with better device mapping"""
    if not isinstance(cmd, dict):
        return cmd

    device = cmd.get("device", "").lower().strip()
    location = cmd.get("location", "").lower().strip()
    action = cmd.get("action", "").lower().strip()

    # Enhanced device name mapping
    device_mapping = {
        # Lighting
        "lights": "light", "lamp": "light", "bulb": "light", "chandelier": "chandelier",
        "led": "led_strip", "strip": "led_strip",
        
        # Climate
        "thermostat": "smart_thermostat", "temp": "smart_thermostat", "temperature": "smart_thermostat",
        "ac": "air_conditioner", "air conditioning": "air_conditioner",
        "heater": "heater", "heating": "heater",
        "humidifier": "humidifier", "dehumidifier": "dehumidifier",
        "air purifier": "air_purifier", "purifier": "air_purifier",
        
        # Security & Access
        "door": "door", "doors": "door", "front door": "front_door", "back door": "back_door",
        "garage door": "garage_door", "lock": "door", "locks": "door",
        "camera": "security_camera", "cameras": "security_camera",
        "alarm": "alarm_system", "security": "alarm_system",
        
        # Entertainment
        "tv": "smart_tv", "television": "smart_tv", "smart tv": "smart_tv",
        "speaker": "smart_speaker", "music": "smart_speaker",
        "gaming console": "gaming_console", "console": "gaming_console",
        "projector": "projector",
        
        # Kitchen
        "oven": "smart_oven", "microwave": "microwave", "coffee": "coffee_machine",
        "coffee maker": "coffee_machine", "coffee machine": "coffee_machine",
        "stove": "stove", "dishwasher": "dishwasher", "fridge": "fridge",
        "toaster": "toaster", "blender": "blender",
        
        # Cleaning
        "vacuum": "robot_vacuum", "robot vacuum": "robot_vacuum",
        "washing machine": "washing_machine", "washer": "washing_machine",
        "dryer": "dryer", "iron": "steam_iron",
        
        # Outdoor
        "sprinkler": "sprinkler_system", "irrigation": "garden_irrigation",
        "pool": "pool_pump", "hot tub": "hot_tub", "grill": "outdoor_grill",
        
        # Other
        "blinds": "smart_blinds", "curtains": "smart_curtains",
        "mirror": "smart_mirror", "scale": "smart_scale",
    }

    # Normalize device
    normalized_device = device_mapping.get(device, device)
    if not normalized_device:
        # Try partial matching for compound terms
        for key, value in device_mapping.items():
            if key in device or device in key:
                normalized_device = value
                break
        else:
            normalized_device = device

    # Enhanced location mapping
    location_mapping = {
        "all": "all", "everywhere": "all", "whole house": "all", "entire house": "all",
        "": "all", "unknown": "all", "here": "living_room", "current room": "living_room",
        
        "bedroom": "bedroom", "bed room": "bedroom", "master bedroom": "bedroom",
        "kitchen": "kitchen", "cooking area": "kitchen",
        "living room": "living_room", "living": "living_room", "lounge": "living_room",
        "bathroom": "bathroom", "bath": "bathroom", "restroom": "bathroom",
        "garage": "garage", "car garage": "garage",
        "garden": "garden", "yard": "garden", "backyard": "garden",
        "front": "front", "entrance": "front",
        "office": "office", "study": "office", "work room": "office",
        "kids room": "kids_room", "children room": "kids_room", "child room": "kids_room",
    }

    normalized_location = location_mapping.get(location, location if location else "all")

    # Enhanced action mapping
    action_mapping = {
        "on": "turn_on", "start": "turn_on", "activate": "turn_on", "enable": "turn_on",
        "off": "turn_off", "stop": "turn_off", "deactivate": "turn_off", "disable": "turn_off",
        "open": "open", "unlock": "unlock", "close": "close", "lock": "lock",
        "status": "get_status", "check": "get_status", "show": "get_status",
        "dim": "dim", "brighten": "brighten", "set": "set",
    }

    normalized_action = action_mapping.get(action, action)

    return {
        "device": normalized_device,
        "location": normalized_location,
        "action": normalized_action,
        "original_device": device,
        "original_location": location,
        "original_action": action
    }

# -------------------
# Enhanced LLM Output Parsing
# -------------------
def safe_parse_multiple_json(raw_output: str) -> Optional[List[Dict]]:
    """Enhanced JSON parsing with better error handling and debugging"""
    if not raw_output or not raw_output.strip():
        print("[DEBUG] Empty or None input to parser")
        return None

    # Handle bytes input
    if isinstance(raw_output, bytes):
        raw_output = raw_output.decode("utf-8", errors="ignore")

    print(f"[DEBUG] Raw LLM output: {repr(raw_output[:200])}...")

    # Clean the output
    cleaned = raw_output.strip()
    # Remove markdown code blocks
    cleaned = re.sub(r"```(?:json)?\s*|\s*```", "", cleaned, flags=re.MULTILINE)
    # Remove common LLM prefixes
    cleaned = re.sub(r"^(Here's the JSON|The JSON is|JSON:|Response:)\s*", "", cleaned, flags=re.IGNORECASE)
    
    print(f"[DEBUG] Cleaned output: {repr(cleaned[:200])}...")

    # Try parsing as complete JSON first
    try:
        parsed = json.loads(cleaned)
        print(f"[DEBUG] Successfully parsed as complete JSON: {type(parsed)}")
        
        if isinstance(parsed, dict):
            return [normalize_command(parsed)]
        elif isinstance(parsed, list):
            return [normalize_command(item) for item in parsed if isinstance(item, dict)]
        else:
            print(f"[DEBUG] Unexpected JSON type: {type(parsed)}")
            return None
            
    except json.JSONDecodeError as e:
        print(f"[DEBUG] JSON parsing failed: {e}")

    # Try extracting JSON objects with regex
    print("[DEBUG] Attempting regex-based JSON extraction...")
    json_objects = []
    
    # Look for JSON objects
    for match in re.finditer(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', cleaned):
        try:
            obj = json.loads(match.group())
            json_objects.append(normalize_command(obj))
            print(f"[DEBUG] Successfully extracted JSON object: {obj}")
        except json.JSONDecodeError:
            print(f"[DEBUG] Failed to parse extracted JSON: {match.group()}")
            continue

    if json_objects:
        print(f"[DEBUG] Returning {len(json_objects)} extracted objects")
        return json_objects

    # Try parsing as nested JSON strings
    print("[DEBUG] Attempting nested JSON string parsing...")
    try:
        if cleaned.startswith('[') and cleaned.endswith(']'):
            parsed_list = json.loads(cleaned)
            if isinstance(parsed_list, list):
                result_objects = []
                for item in parsed_list:
                    if isinstance(item, str):
                        try:
                            parsed_item = json.loads(item)
                            if isinstance(parsed_item, dict):
                                result_objects.append(normalize_command(parsed_item))
                        except json.JSONDecodeError:
                            continue
                    elif isinstance(item, dict):
                        result_objects.append(normalize_command(item))
                
                if result_objects:
                    return result_objects
                    
    except json.JSONDecodeError:
        pass

    print("[DEBUG] All JSON parsing attempts failed")
    return None

# -------------------
# Enhanced Query Processing with Rich XAI
# -------------------
def query_llm(user_input: str) -> Optional[List[Dict]]:
    """Enhanced LLM query with better fallbacks and XAI explanations"""
    print(f"[LLM] Processing user input: '{user_input}'")

    input_lower = user_input.lower().strip()

    # Enhanced pattern matching for immediate recognition
    command_patterns = {
        # Lighting patterns
        r"turn (on|off) (.+) light(?:s)?(?: in (.+))?": lambda m: {
            "device": "light", "action": f"turn_{m.group(1)}", 
            "location": m.group(3) or m.group(2) or "all"
        },
        r"(dim|brighten) (.+) light(?:s)?(?: in (.+))?": lambda m: {
            "device": "light", "action": m.group(1), 
            "location": m.group(3) or m.group(2) or "all"
        },
        
        # Door/Security patterns  
        r"(lock|unlock) (?:the )?(.+) door(?:s?)(?: in (.+))?": lambda m: {
            "device": "door", "action": m.group(1), 
            "location": m.group(3) or m.group(2) or "all"
        },
        r"(lock|unlock) all doors": lambda m: {
            "device": "door", "action": m.group(1), "location": "all"
        },
        
        # TV/Entertainment patterns
        r"turn (on|off) (?:the )?tv(?: in (.+))?": lambda m: {
            "device": "smart_tv", "action": f"turn_{m.group(1)}", 
            "location": m.group(2) or "living_room"
        },
        
        # Thermostat patterns
        r"set (?:the )?thermostat to (\d+)(?: degrees?)?(?: in (.+))?": lambda m: {
            "device": "smart_thermostat", "action": f"set_temperature_{m.group(1)}", 
            "location": m.group(2) or "all"
        },
        
        # General device patterns
        r"turn (on|off) (?:the )?(.+?)(?: in (.+))?": lambda m: {
            "device": m.group(2), "action": f"turn_{m.group(1)}", 
            "location": m.group(3) or "all"
        },
        
        # Status check patterns
        r"(?:check|show|get) (?:the )?status of (.+)": lambda m: {
            "device": m.group(1), "action": "get_status", "location": "all"
        },
    }

    # Try pattern matching first
    for pattern, extractor in command_patterns.items():
        match = re.search(pattern, input_lower)
        if match:
            try:
                command = extractor(match)
                command = normalize_command(command)
                print(f"[LLM] Pattern match successful: {command}")
                return [command]
            except Exception as e:
                print(f"[LLM] Pattern extraction error: {e}")
                continue

    # Enhanced fallback mapping based on keywords
    device_keywords = {
        "light": ["light", "lights", "lamp", "bulb", "illumination"],
        "smart_tv": ["tv", "television", "screen", "display"],
        "smart_thermostat": ["thermostat", "temperature", "temp", "heating", "cooling"],
        "door": ["door", "doors", "lock", "unlock", "entrance"],
        "air_conditioner": ["ac", "air conditioning", "cooling"],
        "heater": ["heater", "heating", "warm"],
        "humidifier": ["humidifier", "humidity", "moisture"],
        "security_camera": ["camera", "security", "surveillance"],
        "smart_speaker": ["speaker", "music", "audio", "sound"],
        "robot_vacuum": ["vacuum", "clean", "robot vacuum"],
        "washing_machine": ["washing machine", "washer", "laundry"],
    }

    action_keywords = {
        "turn_on": ["turn on", "start", "activate", "enable", "power on"],
        "turn_off": ["turn off", "stop", "deactivate", "disable", "power off"],
        "lock": ["lock", "secure"],
        "unlock": ["unlock", "open", "unsecure"],
        "get_status": ["status", "check", "show", "display", "info"],
    }

    # Find best matching device and action
    best_device = None
    best_action = None
    
    for device, keywords in device_keywords.items():
        if any(keyword in input_lower for keyword in keywords):
            best_device = device
            break

    for action, keywords in action_keywords.items():
        if any(keyword in input_lower for keyword in keywords):
            best_action = action
            break

    if best_device and best_action:
        print(f"[LLM] Keyword fallback: device={best_device}, action={best_action}")
        return [normalize_command({
            "device": best_device, 
            "action": best_action, 
            "location": "all"
        })]

    # Try Ollama if available
    print("[LLM] Attempting Ollama call...")
    try:
        enhanced_prompt = f"""
        Convert this smart home command to JSON format:
        Command: "{user_input}"
        
        Return only valid JSON in this format:
        {{"device": "device_name", "location": "room_or_all", "action": "action_name"}}
        
        Available devices: light, smart_tv, smart_thermostat, door, air_conditioner, heater
        Available actions: turn_on, turn_off, lock, unlock, get_status, set_temperature
        Available locations: bedroom, kitchen, living_room, bathroom, all
        """
        
        result = subprocess.run(
            ["ollama", "run", "mistral"],
            input=enhanced_prompt,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="ignore",
            timeout=8  # Increased timeout
        )

        if result.returncode == 0 and result.stdout.strip():
            output = result.stdout.strip()
            print(f"[LLM] Ollama response: {output[:300]}...")
            
            parsed_commands = safe_parse_multiple_json(output)
            if parsed_commands:
                print(f"[LLM] Successfully parsed Ollama output: {parsed_commands}")
                return parsed_commands

    except subprocess.TimeoutExpired:
        print("[LLM] Ollama timed out after 8 seconds")
    except FileNotFoundError:
        print("[LLM] Ollama not found on system")
    except Exception as e:
        print(f"[LLM] Ollama error: {e}")

    # Final fallback - return None to indicate no command recognized
    print("[LLM] No command could be extracted from input")
    return None

# -------------------
# XAI Explanation Generation
# -------------------
def generate_parsing_explanation(user_input: str, parsed_commands: List[Dict]) -> str:
    """Generate rich explanation of how the command was parsed"""
    if not parsed_commands:
        return f"""
🤖 **Command Analysis**:
❌ I couldn't understand the command: "{user_input}"

💡 **Suggestions**:
- Try: "turn on bedroom lights"
- Try: "set thermostat to 22 degrees"  
- Try: "unlock front door"
- Try: "check status of all devices"
"""

    cmd = parsed_commands[0]
    device = cmd.get('device', 'unknown')
    action = cmd.get('action', 'unknown') 
    location = cmd.get('location', 'all')

    explanation = f"""
🤖 **Command Analysis**:
✅ Understood: "{user_input}"

🔍 **Parsed Command**:
• Device: {device.replace('_', ' ').title()}
• Action: {action.replace('_', ' ').title()}  
• Location: {location.replace('_', ' ').title()}

🧠 **Reasoning**:
I identified "{device}" as the target device and "{action}" as the intended action based on natural language patterns and keyword matching.
"""
    
    return explanation

# -------------------
# Enhanced LLMe2e Processor Class
# -------------------
class LLMe2eProcessor:
    """Enhanced processor with rich XAI capabilities"""
    
    def __init__(self):
        self.processing_history = []
    
    def process_states2json(self, states_data: Dict, user_query: str = "", 
                          spatial_context: str = "", habit_context: str = "") -> Dict:
        """Process States2JSON data with XAI explanations"""
        
        print(f"[LLMe2e] Processing States2JSON data with {len(states_data)} states")
        
        # Analyze states for activity patterns
        activity_indicators = self._analyze_states(states_data)
        
        # Predict activity based on patterns
        predicted_activity = self._predict_activity(activity_indicators)
        
        # Generate explanation
        explanation = self._generate_states_explanation(states_data, activity_indicators, predicted_activity)
        
        # Calculate confidence
        confidence = self._calculate_confidence(activity_indicators, predicted_activity)
        
        result = {
            "activity": predicted_activity,
            "confidence": confidence,
            "explanation": explanation,
            "evidence_states": list(activity_indicators.keys())[:5],
            "structured_output": f"ACTIVITY='{predicted_activity}' EXPLANATION='{explanation}'"
        }
        
        self.processing_history.append(result)
        return result
    
    def _analyze_states(self, states_data: Dict) -> Dict:
        """Analyze sensor states to extract activity indicators"""
        indicators = {}
        
        for state_name, time_windows in states_data.items():
            if not time_windows:
                continue
                
            state_lower = state_name.lower()
            
            # Location indicators
            if "kitchen" in state_lower:
                indicators["kitchen_activity"] = indicators.get("kitchen_activity", 0) + len(time_windows)
            if "bedroom" in state_lower:
                indicators["bedroom_activity"] = indicators.get("bedroom_activity", 0) + len(time_windows)
            if "bathroom" in state_lower:
                indicators["bathroom_activity"] = indicators.get("bathroom_activity", 0) + len(time_windows)
            if "living" in state_lower:
                indicators["living_room_activity"] = indicators.get("living_room_activity", 0) + len(time_windows)
                
            # Device indicators
            if "microwave" in state_lower:
                indicators["cooking_device"] = indicators.get("cooking_device", 0) + len(time_windows)
            if "tv" in state_lower:
                indicators["entertainment"] = indicators.get("entertainment", 0) + len(time_windows)
            if "motion" in state_lower or "moving" in state_lower:
                indicators["movement"] = indicators.get("movement", 0) + len(time_windows)
            if "light" in state_lower:
                indicators["lighting"] = indicators.get("lighting", 0) + len(time_windows)
                
        return indicators
    
    def _predict_activity(self, indicators: Dict) -> str:
        """Predict activity based on analyzed indicators"""
        if not indicators:
            return "unknown"
            
        # Activity prediction rules
        if indicators.get("cooking_device", 0) > 0 or indicators.get("kitchen_activity", 0) > 2:
            return "cooking"
        elif indicators.get("entertainment", 0) > 0 and indicators.get("living_room_activity", 0) > 0:
            return "watching_tv"
        elif indicators.get("movement", 0) > 3:
            return "walking"
        elif indicators.get("bathroom_activity", 0) > 1:
            return "personal_care"
        elif indicators.get("bedroom_activity", 0) > 2:
            return "sleeping"
        else:
            return "unknown"
    
    def _generate_states_explanation(self, states_data: Dict, indicators: Dict, activity: str) -> str:
        """Generate rich explanation for state-based activity recognition"""
        active_states = [state for state, windows in states_data.items() if windows]
        
        if activity == "cooking":
            return f"I detected cooking activity based on kitchen sensor activation and cooking device usage. Active sensors: {', '.join(active_states[:3])}"
        elif activity == "watching_tv":
            return f"I identified TV watching from entertainment device activation and living room occupancy. Key indicators: {', '.join(active_states[:3])}"
        elif activity == "walking":
            return f"I recognized walking/movement patterns from multiple motion sensors across different locations. Motion detected: {indicators.get('movement', 0)} times"
        elif activity == "personal_care":
            return f"I determined personal care activity from bathroom sensor patterns and device usage"
        elif activity == "sleeping":
            return f"I inferred sleeping activity from bedroom occupancy and lighting patterns during typical rest hours"
        else:
            return f"I analyzed {len(active_states)} sensor activations but couldn't confidently classify the activity. Most active area: {max(indicators.keys()) if indicators else 'unknown'}"
    
    def _calculate_confidence(self, indicators: Dict, activity: str) -> float:
        """Calculate confidence score for activity prediction"""
        if not indicators or activity == "unknown":
            return 0.3
            
        total_evidence = sum(indicators.values())
        
        # Higher confidence for more evidence and specific patterns
        if total_evidence >= 5:
            return 0.9
        elif total_evidence >= 3:
            return 0.75
        elif total_evidence >= 2:
            return 0.6
        else:
            return 0.4

# -------------------
# LLM Explainer Class
# -------------------
class LLMExplainer:
    """Enhanced explainer for LLM decision-making processes"""
    
    def __init__(self):
        self.explanation_templates = {
            "command_parsing": "I analyzed your command '{input}' and identified {device} as the target device with action {action}",
            "safety_check": "I performed safety checks and {result} the command due to {reason}",
            "device_control": "I successfully {action} the {device} in {location} because {reasoning}",
            "error_handling": "I encountered an issue: {error}. This happened because {cause}"
        }
    
    def explain_command_processing(self, user_input: str, parsed_commands: List[Dict], 
                                 safety_result: Tuple[bool, str], execution_result: str) -> str:
        """Generate comprehensive explanation of command processing"""
        
        explanation_parts = []
        
        # Command parsing explanation
        if parsed_commands:
            cmd = parsed_commands[0]
            explanation_parts.append(
                f"🔍 **Command Understanding**: I analyzed '{user_input}' and recognized it as a request to {cmd.get('action', 'unknown')} the {cmd.get('device', 'unknown')} in {cmd.get('location', 'all')}"
            )
        else:
            explanation_parts.append(
                f"❌ **Command Understanding**: I had difficulty parsing '{user_input}'. Please try rephrasing with clearer device and action terms."
            )
        
        # Safety check explanation
        allowed, message = safety_result[:2]
        if not allowed:
            explanation_parts.append(
                f"🛡️ **Safety Check**: Command was blocked for safety reasons: {message}"
            )
        else:
            explanation_parts.append(
                "✅ **Safety Check**: All safety validations passed"
            )
        
        # Execution explanation
        explanation_parts.append(
            f"⚡ **Execution Result**: {execution_result}"
        )
        
        return "\n\n".join(explanation_parts)
    
    def explain_decision_tree(self, decision_path: List[str]) -> str:
        """Explain the decision-making process step by step"""
        explanation = "🧠 **Decision Process**:\n"
        for i, step in enumerate(decision_path, 1):
            explanation += f"{i}. {step}\n"
        return explanation