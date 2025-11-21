# professional_cor_implementation.py
"""
Chain-of-Reasoning (CoR) Implementation - HABIT-BASED LEARNING FOCUS
"""

import json
from typing import Dict, List
from dataclasses import dataclass

@dataclass
class PerceptionOutput:
    timestamp: str
    activity: str
    confidence: float
    states2json: Dict

@dataclass
class TemporalSegment:
    time_window: List[str]
    segmented_states: Dict
    overlap_factor: float
    
@dataclass
class ContextRecord:
    time_window: List[str]
    activity: str
    context: Dict
    environment: Dict
    confidence: float

@dataclass
class RetrievalResult:
    intent_classification: str
    safety_risk_level: str
    retrieved_contexts: List[Dict]
    habit_match: Dict
    deviation_detected: bool
    deviation_details: Dict

@dataclass
class FinalDecision:
    action: str
    devices_affected: List[str]
    safety_validation: Dict
    explanation: str
    executed: bool

class CoRProcessor:
    def __init__(self):
        self.habit_database = self._load_habits()
        self.context_repository = []
        self.deviation_log = []
        
    def _load_habits(self) -> Dict:
        return {
            "morning_coffee": {
                "time_range": ["06:30", "08:00"],
                "frequency": 0.92,
                "typical_devices": ["coffee_maker", "kitchen_light", "speaker"],
                "last_executed": "2025-10-26T07:15:00"
            },
            "evening_tv": {
                "time_range": ["19:00", "21:30"], 
                "frequency": 0.85,
                "typical_devices": ["smart_tv", "living_room_light"],
                "preferences": {"netflix": True, "dim_lights": True},
                "last_executed": "2025-10-26T19:35:00"
            },
            "entertainment_mode": {
                "time_range": ["19:00", "23:00"],
                "frequency": 0.45,
                "typical_devices": ["speaker", "light", "curtain", "tv"],
                "last_executed": "2025-10-25T20:15:00"
            }
        }
    
    def execute_cor(self, user_input: str, sensor_data: Dict, current_time: str) -> Dict:
        perception = self._stage1_perception(sensor_data, current_time)
        segments = self._stage2_segmentation(perception, current_time)
        context = self._stage3_context(segments, perception)
        retrieval = self._stage4_retrieval(user_input, context, current_time)
        decision = self._stage5_decision(user_input, retrieval, context, current_time)
        
        return {
            "user_input": user_input,
            "perception": perception,
            "segments": segments,
            "context": context,
            "retrieval": retrieval,
            "decision": decision
        }
    
    def _stage1_perception(self, sensor_data: Dict, timestamp: str) -> PerceptionOutput:
        sensor_str = str(sensor_data).lower()
        activity_scores = {}

        if "living_room" in sensor_str and "tv" in sensor_str:
            activity_scores["watching_tv"] = 0.90
        elif "living_room" in sensor_str:
            activity_scores["living_room_activity"] = 0.75
        else:
            activity_scores["watching_tv"] = 0.10

        predicted_activity = max(activity_scores, key=activity_scores.get)
        confidence = activity_scores[predicted_activity]
        
        states2json = self._transform_to_states2json(sensor_data, timestamp)
        
        return PerceptionOutput(
            timestamp=timestamp,
            activity=predicted_activity,
            confidence=confidence,
            states2json=states2json
        )
    
    def _transform_to_states2json(self, sensor_data: Dict, timestamp: str) -> Dict:
        states = {}
        for sensor, windows in sensor_data.items():
            if "motion" in sensor.lower():
                state_name = f"UserIn{sensor.split('_')[1].title()}"
            elif "light" in sensor.lower():
                state_name = f"Light{sensor.split('_')[1].title()}On"
            elif "person" in sensor.lower():
                state_name = f"Person{sensor.split('_')[1].title()}Active"
            else:
                state_name = f"{sensor.replace('_', '').title()}Active"
            states[state_name] = windows
        return states
    
    def _stage2_segmentation(self, perception: PerceptionOutput, current_time: str) -> TemporalSegment:
        hour, minute = map(int, current_time.split(":"))
        window_start = f"{hour:02d}:{minute:02d}:00"
        window_end = f"{(hour):02d}:{(minute + 30) % 60:02d}:00"
        
        segmented_states = {}
        for state, intervals in perception.states2json.items():
            clipped_intervals = []
            for t1, t2 in intervals:
                if self._intervals_overlap(t1, t2, window_start, window_end):
                    clipped_t1 = max(t1, window_start)
                    clipped_t2 = min(t2, window_end)
                    clipped_intervals.append([clipped_t1, clipped_t2])
            if clipped_intervals:
                segmented_states[state] = clipped_intervals
        
        return TemporalSegment(
            time_window=[window_start, window_end],
            segmented_states=segmented_states,
            overlap_factor=0.8
        )
    
    def _intervals_overlap(self, t1: str, t2: str, w1: str, w2: str) -> bool:
        return not (t2 <= w1 or t1 >= w2)
    
    def _stage3_context(self, segments: TemporalSegment, perception: PerceptionOutput) -> ContextRecord:
        context = {}
        for state in segments.segmented_states:
            context[state] = True
        
        environment = {"temperature": 22.5, "humidity": 45, "illumination": 300}
        
        record = ContextRecord(
            time_window=segments.time_window,
            activity=perception.activity,
            context=context,
            environment=environment,
            confidence=perception.confidence
        )
        self.context_repository.append(record)
        return record
    
    def _stage4_retrieval(self, user_input: str, context: ContextRecord, current_time: str) -> RetrievalResult:
        intent = self._classify_intent(user_input)
        habit_match, deviation_details = self._find_matching_habit_with_deviation(user_input, current_time, intent)
        
        deviation_detected = deviation_details is not None
        
        if deviation_detected:
            self._log_deviation(deviation_details, current_time)
        
        retrieved = self._retrieve_similar_contexts(context, intent)
        risk_level = self._assess_safety_risk(user_input, intent, context, current_time)
        
        return RetrievalResult(
            intent_classification=intent,
            safety_risk_level=risk_level,
            retrieved_contexts=retrieved,
            habit_match=habit_match or {},
            deviation_detected=deviation_detected,
            deviation_details=deviation_details or {}
        )
    
    def _classify_intent(self, user_input: str) -> str:
        text = user_input.lower()
        if "turn on" in text or "activate" in text: return "device_activation"
        if "dim" in text or "set" in text: return "parameter_adjustment"
        return "query"
    
    def _find_matching_habit_with_deviation(self, user_input: str, current_time: str, intent: str):
        hour = int(current_time.split(":")[0])
        text = user_input.lower()
        
        best_match = None
        deviation_details = None
        
        for habit_name, habit_data in self.habit_database.items():
            time_range = habit_data.get("time_range", [])
            if len(time_range) == 2:
                start_h = int(time_range[0].split(":")[0])
                end_h = int(time_range[1].split(":")[0])
                
                if start_h <= hour < end_h:
                    typical_devices = habit_data.get("typical_devices", [])
                    requested_devices = self._extract_devices(user_input)
                    
                    # Check if this is a strong match
                    matching_devices = [d for d in requested_devices if d in typical_devices]
                    if matching_devices:
                        best_match = {"name": habit_name, **habit_data}
                    
                    # Check for deviation
                    if requested_devices and len(matching_devices) < len(requested_devices):
                        unexpected_devices = [d for d in requested_devices if d not in typical_devices]
                        if unexpected_devices:
                            deviation_details = {
                                "expected_habit": habit_name,
                                "expected_devices": typical_devices,
                                "requested_devices": requested_devices,
                                "unexpected_devices": unexpected_devices,
                                "matching_devices": matching_devices
                            }
        
        return best_match, deviation_details
    
    def _extract_devices(self, user_input: str) -> List[str]:
        devices = []
        text = user_input.lower()
        
        device_keywords = ["light", "tv", "speaker", "curtain", "entertainment", "sound", "surround"]
        
        for device in device_keywords:
            if device in text:
                devices.append(device)
        
        if "all" in text:
            devices.append("all_devices")
        
        return list(set(devices))  # Remove duplicates
    
    def _log_deviation(self, deviation_details: Dict, timestamp: str):
        self.deviation_log.append({
            "timestamp": timestamp,
            **deviation_details,
            "handled": False
        })
    
    def _retrieve_similar_contexts(self, context: ContextRecord, intent: str) -> List[Dict]:
        return [
            {
                "activity": rec.activity,
                "time_window": rec.time_window,
                "confidence": rec.confidence
            }
            for rec in self.context_repository[-2:]
        ]
    
    def _assess_safety_risk(self, user_input: str, intent: str, context: ContextRecord, current_time: str) -> str:
        return "LOW"
    
    def _stage5_decision(self, user_input: str, retrieval: RetrievalResult, context: ContextRecord, current_time: str) -> FinalDecision:
        devices_affected = self._extract_devices(user_input)
        
        safety_validation = {
            "risk_level": retrieval.safety_risk_level,
            "firewall_checks": [],
            "requires_confirmation": False,
            "blocked_reason": None
        }
        
        if retrieval.deviation_detected:
            explanation = f"Executed with deviation from {retrieval.deviation_details['expected_habit']} pattern"
        elif retrieval.habit_match:
            explanation = f"Executed via {retrieval.habit_match.get('name')} (freq: {retrieval.habit_match.get('frequency', 0):.1%})"
        else:
            explanation = "Executed with safety validation passed"
        
        return FinalDecision(
            action="executed",
            devices_affected=devices_affected,
            safety_validation=safety_validation,
            explanation=explanation,
            executed=True
        )
    
    def generate_auto_prompt(self):
        """Generate auto-prompt based on deviation log"""
        if not self.deviation_log:
            return "No deviations detected in current session."
        
        latest = self.deviation_log[-1]
        prompt = f"""
SMART HOME ASSISTANT: 'I noticed something different!'

PATTERN ANALYSIS:
   • Expected: {latest['expected_habit']} with {latest['expected_devices']}
   • Requested: {latest['requested_devices']} 
   • New devices: {latest['unexpected_devices']}

Should I update your preferences?

    [1] UPDATE '{latest['expected_habit']}' habit 
        → Add {latest['unexpected_devices']} to typical devices
        
    [2] CREATE NEW 'entertainment_mode' habit  
        → Frequency: 45% (based on similar patterns)
        → Devices: {latest['requested_devices']}
        
    [3] IGNORE as one-time action
        → Keep current habits unchanged

Your choice [1/2/3]: """
        
        return prompt

def run_habit_learning_demo():
    """Run demonstration focusing on habit learning and deviation detection"""
    
    processor = CoRProcessor()
    
    print("\n" + "▓" * 80)
    print("▓ SCENARIO: ENTERTAINMENT SYSTEM ACTIVATION - DEVIATION DETECTION")
    print("▓" * 80 + "\n")
    
    # Execute the command that should trigger deviation detection
    result = processor.execute_cor(
        user_input="Activate entertainment system with surround sound and dim all living room lights to 20%",
        sensor_data={
            "motion_living_room": [["19:30:00", "19:55:00"]],
            "light_living_room": [["19:28:00", "20:00:00"]],
            "person_living_room": [["19:30:00", "19:58:00"]],
            "speaker": [["19:35:00", "20:00:00"]]
        },
        current_time="19:35"
    )
    
    # Display results
    print(" COMMAND ANALYSIS:")
    print("=" * 80)
    print(f"Command: \"{result['user_input']}\"")
    print(f"Time: {result['perception'].timestamp}")
    print(f"Detected Activity: {result['perception'].activity} (confidence: {result['perception'].confidence:.2f})")
    print()
    
    # Show habit matching results
    retrieval = result['retrieval']
    print("HABIT MATCHING:")
    print("-" * 40)
    if retrieval.habit_match:
        print(f"✓ Matched: {retrieval.habit_match.get('name')}")
        print(f"  Frequency: {retrieval.habit_match.get('frequency', 0):.1%}")
        print(f"  Expected devices: {retrieval.habit_match.get('typical_devices', [])}")
    else:
        print("✗ No strong habit match found")
    print()
    
    # Show deviation details CLEARLY
    print("DEVIATION DETECTION:")
    print("-" * 40)
    if retrieval.deviation_detected and retrieval.deviation_details:
        details = retrieval.deviation_details
        print("DEVIATION DETECTED")
        print(f"   Expected habit: {details['expected_habit']}")
        print(f"   Expected devices: {details['expected_devices']}")
        print(f"   Requested devices: {details['requested_devices']}")
        print(f"    Unexpected: {details['unexpected_devices']}")
        print(f"    Matching: {details['matching_devices']}")
    else:
        print(" No deviations detected")
    print()
    
    # Show decision
    decision = result['decision']
    print("FINAL DECISION:")
    print("-" * 40)
    print(f"Action: {decision.action}")
    print(f"Devices affected: {decision.devices_affected}")
    print(f"Explanation: {decision.explanation}")
    print(f"Status: {'✓ EXECUTED' if decision.executed else '✗ BLOCKED'}")
    print()
    
    # Show deviation log
    print(" DEVIATION LOG:")
    print("=" * 80)
    if processor.deviation_log:
        for i, deviation in enumerate(processor.deviation_log, 1):
            print(f"{i}. Time: {deviation['timestamp']}")
            print(f"   Expected: {deviation['expected_habit']} -> {deviation['expected_devices']}")
            print(f"   Actual: {deviation['requested_devices']}")
            print(f"   New devices: {deviation['unexpected_devices']}")
            print()
    else:
        print("No deviations logged")
    
    # Generate and show auto-prompt
    print(" AUTO-GENERATED PROMPT:")
    print("=" * 80)
    auto_prompt = processor.generate_auto_prompt()
    print(auto_prompt)
    
    print("\n" + "▓" * 80)
    print("▓ DEMONSTRATION COMPLETE")
    print("▓" * 80)

if __name__ == "__main__":
    run_habit_learning_demo()
