# explanation_generator.py
import json
import logging
from datetime import datetime

class ActivityExplainer:
    def __init__(self, llm_interface, rag_engine=None):
        self.llm = llm_interface
        self.rag = rag_engine
        self.logger = logging.getLogger(__name__)
    
    def generate_explanation(self, predicted_activity, time_window, sensor_data, context):
        """
        Generate natural language explanation for activity prediction
        """
        try:
            # Prepare structured data similar to your example
            structured_data = {
                "Prediction": predicted_activity,
                "Time window": time_window,
                "Sensor Events": self._extract_key_events(sensor_data),
                "Context": context
            }
            
            # Create prompt template
            prompt = self._create_explanation_prompt(structured_data)
            
            # Get explanation from LLM
            explanation = self.llm.generate_response(prompt)
            
            return {
                "structured_data": structured_data,
                "explanation": explanation
            }
        except Exception as e:
            self.logger.error(f"Error generating explanation: {e}")
            return self._generate_fallback_explanation(predicted_activity, time_window, sensor_data)
    
    def _create_explanation_prompt(self, data):
        return f"""
Based on the following sensor data and context, explain why the activity '{data['Prediction']}' was predicted:

Time Window: {data['Time window']}
Key Events: {json.dumps(data['Sensor Events'], indent=2)}
Context: {data['Context']}

Provide a natural language explanation similar to this format:
"I predicted the activity of X because [reason1]. Additionally, [reason2]. Finally, [reason3]."

Focus on:
- Temporal patterns within the time window
- Sensor correlations and sequences  
- Location context and movements
- Object interactions and usage
- Duration and timing patterns

Keep the explanation concise but informative, citing specific evidence from the data.
"""
    
    def _extract_key_events(self, sensor_data):
        """Extract and format key sensor events for explanation"""
        key_events = {}
        
        if isinstance(sensor_data, dict):
            for sensor, events in sensor_data.items():
                if events and len(events) > 0:
                    key_events[sensor] = events
        
        return key_events
    
    def _generate_fallback_explanation(self, activity, time_window, sensor_data):
        """Generate a basic explanation if LLM fails"""
        return {
            "structured_data": {
                "Prediction": activity,
                "Time window": time_window,
                "Sensor Events": sensor_data,
                "Context": "Basic context"
            },
            "explanation": f"I predicted the activity of {activity} based on sensor patterns observed between {time_window[0]} and {time_window[1]}. The sensor data indicates characteristic patterns associated with this activity."
        }
    
    def format_output(self, explanation_result, figure_number=1):
        """Format output like your LLMExplainer example"""
        structured = explanation_result['structured_data']
        explanation = explanation_result['explanation']
        
        # Format sensor events as in your example
        sensor_output = ""
        for sensor, events in structured['Sensor Events'].items():
            if events:
                sensor_output += f'    "{sensor}": {events},\n'
        
        output = f"""Prediction {structured['Prediction']};
{{
    "Time window": {structured['Time window']}
{sensor_output.rstrip(',\n')}
}}

Fig. {figure_number}. SmartHomeExplainer: Example of activity prediction explanation.

SmartHomeExplainer Output

{explanation}

Fig. {figure_number + 1}. SmartHomeExplainer: Output example
"""
        return output