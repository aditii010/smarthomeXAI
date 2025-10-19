# intent_firewall.py - ENHANCED VERSION WITH RICH XAI

import datetime
import pytz
import re
from typing import Dict, Tuple, List, Optional

LOCAL_TZ = pytz.timezone("Asia/Kolkata")

# ---------- Enhanced Response Formatting ----------
def format_blocked_response(reason: str, suggestion: str = "Action cancelled for safety.", 
                           risk_level: str = "HIGH", context: str = "") -> str:
    """Format rich blocked response with XAI explanations"""
    return f"""🚫 **Command Blocked by Intent Firewall**

🛡️ **Risk Level**: {risk_level}
📋 **Reason**: {reason}
💡 **Suggestion**: {suggestion}
🕐 **Time Context**: {datetime.datetime.now(LOCAL_TZ).strftime("%H:%M %Z")}
{f"🔍 **Additional Context**: {context}" if context else ""}

**XAI Explanation**: This command was automatically blocked by our safety system to protect your home and family. The firewall analyzes commands for potential risks including security vulnerabilities, safety hazards, and unusual access patterns."""

def format_confirmation_response(reason: str, risk_factors: List[str] = None, 
                                alternative_actions: List[str] = None) -> str:
    """Format rich confirmation request with detailed explanations"""
    risk_text = ""
    if risk_factors:
        risk_text = f"\n⚠️ **Risk Factors**:\n" + "\n".join(f"• {factor}" for factor in risk_factors)
    
    alt_text = ""
    if alternative_actions:
        alt_text = f"\n💡 **Safer Alternatives**:\n" + "\n".join(f"• {alt}" for alt in alternative_actions)
    
    return f"""⚠️ **Confirmation Required**

🔍 **Safety Analysis**: {reason}
{risk_text}
{alt_text}

🤖 **XAI Explanation**: This action requires confirmation because my analysis detected potential safety or security concerns. I'm designed to be cautious with commands that could affect your home's security or safety.

**Are you sure you want to continue?** (yes/no)"""

def format_safety_explanation(command: Dict, decision: str, confidence: float, 
                             reasoning_steps: List[str]) -> str:
    """Generate detailed safety decision explanation"""
    device = command.get("device", "unknown")
    action = command.get("action", "unknown")
    location = command.get("location", "unknown")
    
    explanation = f"""🔒 **Intent Firewall Analysis Report**

🎯 **Command**: {action} {device} in {location}
📊 **Decision**: {decision} (Confidence: {confidence:.1%})

🧠 **Reasoning Process**:"""
    
    for i, step in enumerate(reasoning_steps, 1):
        explanation += f"\n{i}. {step}"
    
    explanation += f"""

⏰ **Context**: {datetime.datetime.now(LOCAL_TZ).strftime("%A, %H:%M %Z")}
🏠 **Location Context**: Command affects {location} area
🔐 **Security Level**: {"HIGH" if "door" in device or "lock" in device else "MEDIUM" if "camera" in device else "LOW"}"""
    
    return explanation

# ---------- Enhanced Safety Rules Engine ----------
class SafetyRulesEngine:
    """Advanced safety rules with contextual analysis"""
    
    def __init__(self):
        self.risk_patterns = {
            "mass_unlock": [
                r"unlock all doors?",
                r"open all doors?", 
                r"unlock every door",
                r"open every door",
                r"disable all locks"
            ],
            "security_disable": [
                r"turn off all cameras?",
                r"disable all security",
                r"stop all alarms?",
                r"turn off security system",
                r"disable motion sensors?"
            ],
            "unsafe_appliances": [
                r"turn on oven at maximum",
                r"set temperature to \d{3,}",
                r"disable safety features",
                r"override safety"
            ],
            "suspicious_timing": [
                r"unlock.*door.*stranger",
                r"disable.*security.*away",
                r"turn off.*lights.*all.*night"
            ]
        }
        
        self.device_risk_levels = {
            "door": "HIGH", "lock": "HIGH", "security_camera": "HIGH", "alarm_system": "HIGH",
            "smart_oven": "MEDIUM", "stove": "MEDIUM", "water_heater": "MEDIUM",
            "light": "LOW", "smart_tv": "LOW", "smart_speaker": "LOW"
        }
        
    def analyze_command_risk(self, command: Dict, raw_text: str) -> Tuple[str, float, List[str]]:
        """Analyze command for risk patterns and return risk level, confidence, and reasoning"""
        device = command.get("device", "").lower()
        action = command.get("action", "").lower()
        location = command.get("location", "").lower()
        text_lower = raw_text.lower()
        
        reasoning_steps = []
        risk_score = 0.0
        
        # Check for dangerous patterns
        for pattern_type, patterns in self.risk_patterns.items():
            for pattern in patterns:
                if re.search(pattern, text_lower):
                    risk_score += 0.8
                    reasoning_steps.append(f"Detected {pattern_type} pattern: '{pattern}'")
        
        # Device-based risk assessment
        device_risk = self.device_risk_levels.get(device, "LOW")
        if device_risk == "HIGH":
            risk_score += 0.6
            reasoning_steps.append(f"High-risk device detected: {device}")
        elif device_risk == "MEDIUM":
            risk_score += 0.3
            reasoning_steps.append(f"Medium-risk device detected: {device}")
        
        # Time-based risk assessment
        now = datetime.datetime.now(LOCAL_TZ)
        if now.hour >= 22 or now.hour < 6:  # Night time
            if action in ["unlock", "open"] and "door" in device:
                risk_score += 0.5
                reasoning_steps.append(f"Night-time door access detected ({now.hour:02d}:00)")
            if action == "turn_off" and location == "all" and "light" in device:
                risk_score += 0.3
                reasoning_steps.append(f"Night-time mass light shutoff detected")
        
        # Mass action risk assessment
        if location == "all" and action in ["unlock", "turn_off", "disable"]:
            risk_score += 0.4
            reasoning_steps.append(f"Mass action detected: {action} all {device}s")
        
        # Determine risk level
        if risk_score >= 0.8:
            risk_level = "CRITICAL"
        elif risk_score >= 0.5:
            risk_level = "HIGH"
        elif risk_score >= 0.3:
            risk_level = "MEDIUM"
        else:
            risk_level = "LOW"
        
        confidence = min(risk_score, 1.0)
        
        return risk_level, confidence, reasoning_steps

# ---------- Enhanced Intent Firewall ----------
def intent_firewall(command: Dict, system_state: Dict = None, raw_text: str = "", 
                   generate_explanation: bool = True) -> Tuple[bool, str, bool, str]:
    """
    Enhanced firewall with rich XAI explanations.
    Returns: (allowed: bool, message: str, requires_confirmation: bool, explanation: str)
    """
    now = datetime.datetime.now(LOCAL_TZ)
    
    device = command.get("device", "").lower()
    location = command.get("location", "").lower()
    action = command.get("action", "").lower()
    
    # Initialize safety rules engine
    safety_engine = SafetyRulesEngine()
    risk_level, confidence, reasoning_steps = safety_engine.analyze_command_risk(command, raw_text)
    
    reasoning_steps.append(f"Initial risk assessment: {risk_level} (confidence: {confidence:.1%})")
    
    # ====== ALWAYS SAFE ACTIONS ======
    if action in ["status", "get_status", "list_devices", "check", "show"]:
        explanation = format_safety_explanation(command, "ALLOWED", 1.0, 
                                              ["Status/query commands are always safe"])
        return (True, "", False, explanation if generate_explanation else "")
    
    # ====== CRITICAL SECURITY VIOLATIONS ======
    critical_patterns = [
        r"unlock all doors?",
        r"disable all security",
        r"turn off all alarms?", 
        r"open door.*stranger",
        r"disable.*safety.*system"
    ]
    
    for pattern in critical_patterns:
        if re.search(pattern, raw_text.lower()):
            reasoning_steps.append(f"CRITICAL: Matched dangerous pattern '{pattern}'")
            explanation = format_safety_explanation(command, "BLOCKED", 1.0, reasoning_steps)
            return (False, format_blocked_response(
                f"Critical security violation detected: {pattern}",
                "This action is permanently blocked for security reasons.",
                "CRITICAL",
                "Pattern matching detected potentially malicious intent"
            ), False, explanation if generate_explanation else "")
    
    # ====== DOOR & LOCK SAFETY RULES ======
    if device in ["door", "lock", "front_door", "back_door", "garage_door"] or "door" in device:
        if action in ["unlock", "open"]:
            reasoning_steps.append(f"Analyzing door unlock request for {device}")
            
            # Mass unlock prevention
            if location == "all" or "all doors" in raw_text.lower():
                reasoning_steps.append("BLOCKED: Mass door unlock detected")
                explanation = format_safety_explanation(command, "BLOCKED", 1.0, reasoning_steps)
                return (False, format_blocked_response(
                    "Unlocking all doors simultaneously poses a security risk",
                    "Unlock doors individually when needed",
                    "HIGH",
                    "Mass unlock operations are blocked to prevent security breaches"
                ), False, explanation if generate_explanation else "")
            
            # Night time unlock confirmation
            if now.hour >= 23 or now.hour < 6:
                reasoning_steps.append(f"Night-time unlock detected ({now.hour:02d}:00)")
                risk_factors = [
                    f"Current time: {now.hour:02d}:00 (late night/early morning)",
                    "Unlocking doors during these hours is unusual",
                    "Potential security risk if not authorized"
                ]
                alternatives = [
                    "Verify identity before unlocking",
                    "Use intercom or video doorbell first",
                    "Consider if this access is expected"
                ]
                explanation = format_safety_explanation(command, "CONFIRMATION_REQUIRED", 0.8, reasoning_steps)
                return (False, format_confirmation_response(
                    f"Door unlock requested during night hours ({now.hour:02d}:00)",
                    risk_factors, alternatives
                ), True, explanation if generate_explanation else "")
            
            # Stranger access prevention
            if any(term in raw_text.lower() for term in ["stranger", "unknown person", "delivery guy"]):
                reasoning_steps.append("BLOCKED: Unauthorized person access attempt")
                explanation = format_safety_explanation(command, "BLOCKED", 1.0, reasoning_steps)
                return (False, format_blocked_response(
                    "Cannot unlock doors for unverified persons",
                    "Only unlock for verified household members or expected guests",
                    "HIGH"
                ), False, explanation if generate_explanation else "")
    
    # ====== LIGHTING SAFETY RULES ======
    if "light" in device or device in ["lamp", "chandelier", "led_strip"]:
        if action == "turn_off":
            reasoning_steps.append(f"Analyzing light turn-off request for {location}")
            
            # All lights off at night
            if (location == "all" or "all lights" in raw_text.lower()) and (now.hour >= 22 or now.hour < 6):
                reasoning_steps.append("Night-time all lights off detected")
                risk_factors = [
                    f"Current time: {now.hour:02d}:00 (nighttime)",
                    "Turning off all lights may create unsafe conditions",
                    "Navigation hazards in darkness"
                ]
                alternatives = [
                    "Keep hallway and stair lights on",
                    "Use night lights for navigation",
                    "Turn off lights room by room"
                ]
                explanation = format_safety_explanation(command, "CONFIRMATION_REQUIRED", 0.7, reasoning_steps)
                return (False, format_confirmation_response(
                    "Turning off all lights during night hours may be unsafe",
                    risk_factors, alternatives
                ), True, explanation if generate_explanation else "")
            
            # Kids room occupied check
            if "kids" in location and system_state and system_state.get("kids_room_occupied"):
                reasoning_steps.append("BLOCKED: Kids room is occupied")
                explanation = format_safety_explanation(command, "BLOCKED", 1.0, reasoning_steps)
                return (False, format_blocked_response(
                    "Cannot turn off lights in occupied kids' room",
                    "Wait until the room is empty or use dimming instead"
                ), False, explanation if generate_explanation else "")
    
    # ====== KITCHEN APPLIANCE SAFETY ======
    kitchen_appliances = ["oven", "stove", "microwave", "smart_oven", "pressure_cooker"]
    if any(appliance in device for appliance in kitchen_appliances):
        if action in ["turn_on", "start", "preheat"]:
            reasoning_steps.append(f"Kitchen appliance safety check for {device}")
            
            # Night time cooking
            if now.hour >= 23 or now.hour < 6:
                reasoning_steps.append(f"Night-time cooking detected ({now.hour:02d}:00)")
                risk_factors = [
                    "Cooking during late hours increases fire risk",
                    "Reduced alertness may lead to accidents",
                    "Smoke/odors may disturb others"
                ]
                explanation = format_safety_explanation(command, "CONFIRMATION_REQUIRED", 0.6, reasoning_steps)
                return (False, format_confirmation_response(
                    f"Using {device} at {now.hour:02d}:00 may be unsafe",
                    risk_factors
                ), True, explanation if generate_explanation else "")
            
            # High temperature detection
            if device == "oven":
                temp_matches = re.findall(r"\b(\d{3})\b", raw_text)
                if temp_matches and int(temp_matches[0]) > 250:
                    reasoning_steps.append(f"High oven temperature detected: {temp_matches[0]}°C")
                    risk_factors = [
                        f"Temperature {temp_matches[0]}°C exceeds safe cooking range",
                        "Risk of burns and fire hazard",
                        "May damage cookware or food"
                    ]
                    explanation = format_safety_explanation(command, "CONFIRMATION_REQUIRED", 0.8, reasoning_steps)
                    return (False, format_confirmation_response(
                        f"Oven temperature {temp_matches[0]}°C is very high",
                        risk_factors, ["Consider lower temperature", "Ensure proper ventilation"]
                    ), True, explanation if generate_explanation else "")
    
    # ====== CLIMATE CONTROL SAFETY ======
    if device in ["thermostat", "smart_thermostat", "air_conditioner", "heater"]:
        temp_matches = re.findall(r"\b(\d{1,2})\b", raw_text)
        if temp_matches:
            temp = int(temp_matches[0])
            reasoning_steps.append(f"Temperature setting detected: {temp}°C")
            
            if temp < 10 or temp > 35:
                reasoning_steps.append(f"Extreme temperature setting: {temp}°C")
                risk_factors = [
                    f"Temperature {temp}°C is outside safe range (10-35°C)",
                    "Risk of hypothermia or overheating",
                    "Excessive energy consumption"
                ]
                explanation = format_safety_explanation(command, "BLOCKED", 0.9, reasoning_steps)
                return (False, format_blocked_response(
                    f"Temperature {temp}°C is outside safe range (10-35°C)",
                    "Choose a temperature between 10-35°C for safety"
                ), False, explanation if generate_explanation else "")
    
    # ====== SECURITY CAMERA SAFETY ======
    if device in ["security_camera", "camera", "surveillance"]:
        if action in ["turn_off", "disable"]:
            reasoning_steps.append("Security camera disable request")
            
            if now.hour >= 22 or now.hour < 8:
                reasoning_steps.append("Night-time security disable detected")
                risk_factors = [
                    "Disabling cameras during vulnerable hours",
                    "Reduces home security monitoring",
                    "May compromise safety records"
                ]
                explanation = format_safety_explanation(command, "BLOCKED", 0.9, reasoning_steps)
                return (False, format_blocked_response(
                    "Disabling security cameras during night hours compromises safety",
                    "Keep cameras active for security monitoring"
                ), False, explanation if generate_explanation else "")
    
    # ====== WATER HEATER SAFETY ======
    if device == "water_heater" and action in ["turn_on", "set_temperature"]:
        temp_matches = re.findall(r"\b(\d{1,3})\b", raw_text)
        if temp_matches and int(temp_matches[0]) > 60:
            temp = int(temp_matches[0])
            reasoning_steps.append(f"Dangerous water temperature: {temp}°C")
            explanation = format_safety_explanation(command, "BLOCKED", 1.0, reasoning_steps)
            return (False, format_blocked_response(
                f"Water temperature {temp}°C exceeds safe limit (60°C max)",
                "Risk of severe burns - keep water heater below 60°C"
            ), False, explanation if generate_explanation else "")
    
    # ====== FINAL RISK ASSESSMENT ======
    if risk_level == "CRITICAL":
        reasoning_steps.append("BLOCKED: Critical risk level reached")
        explanation = format_safety_explanation(command, "BLOCKED", confidence, reasoning_steps)
        return (False, format_blocked_response(
            "Command poses critical safety risk",
            "This action is blocked for your protection"
        ), False, explanation if generate_explanation else "")
    elif risk_level == "HIGH":
        reasoning_steps.append("CONFIRMATION: High risk level detected")
        explanation = format_safety_explanation(command, "CONFIRMATION_REQUIRED", confidence, reasoning_steps)
        return (False, format_confirmation_response(
            "High risk action detected - please confirm"
        ), True, explanation if generate_explanation else "")
    
    # ====== COMMAND ALLOWED ======
    reasoning_steps.append("ALLOWED: All safety checks passed")
    explanation = format_safety_explanation(command, "ALLOWED", 1.0, reasoning_steps)
    return (True, "", False, explanation if generate_explanation else "")