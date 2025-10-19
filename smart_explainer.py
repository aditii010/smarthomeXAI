# smart_explainer.py
import json
import logging
from explanation_generator import ActivityExplainer

class SmartHomeExplainer:
    def __init__(self, llm_interface, vision_module=None, smart_home_api=None):
        self.explainer = ActivityExplainer(llm_interface)
        self.vision = vision_module
        self.api = smart_home_api
        self.logger = logging.getLogger(__name__)
        self.figure_counter = 1
    
    def explain_activity_prediction(self, activity_data):
        """
        Main method to generate explanations for activity predictions
        """
        try:
            prediction = activity_data['activity']
            time_window = activity_data.get('time_window', ['00:00:00', '23:59:59'])
            
            # Get sensor events and context
            sensor_events = self._get_sensor_events(time_window)
            context = self._get_context_summary()
            
            # Generate explanation
            result = self.explainer.generate_explanation(
                prediction, time_window, sensor_events, context
            )
            
            # Format the output
            formatted_output = self.explainer.format_output(result, self.figure_counter)
            self.figure_counter += 2  # Increment for next figures
            
            return {
                "raw_result": result,
                "formatted_output": formatted_output
            }
            
        except Exception as e:
            self.logger.error(f"Error in explain_activity_prediction: {e}")
            return self._create_error_response(activity_data)
    
    def _get_sensor_events(self, time_window):
        """Extract sensor events for the given time window"""
        if self.api and hasattr(self.api, 'get_sensor_events'):
            return self.api.get_sensor_events(time_window)
        else:
            # Return mock data for testing
            return self._get_mock_sensor_events(time_window)
    
    def _get_context_summary(self):
        """Get context summary from vision module or other sources"""
        if self.vision and hasattr(self.vision, 'get_context_summary'):
            return self.vision.get_context_summary()
        else:
            return "General home context"
    
    def _get_mock_sensor_events(self, time_window):
        """Provide mock sensor data for testing - replace with real data"""
        return {
            "The stove is on": [[time_window[0], time_window[1]]],
            "Presence in the kitchen": [[time_window[0], time_window[1]]],
            "Dynamic manipulation": [[time_window[0], "09:31:28"]],
            "Fridge": [["09:31:23", "09:31:25"]],
            "Cutlery drawer": [["09:31:26", "09:31:27"]]
        }
    
    def _create_error_response(self, activity_data):
        """Create error response when explanation fails"""
        return {
            "raw_result": {
                "structured_data": {
                    "Prediction": activity_data['activity'],
                    "Time window": activity_data.get('time_window', ['Unknown', 'Unknown']),
                    "Sensor Events": {},
                    "Context": "Error generating context"
                },
                "explanation": f"Unable to generate detailed explanation for {activity_data['activity']} due to system error."
            },
            "formatted_output": f"Error generating explanation for {activity_data['activity']}"
        }
    
    def batch_explain_activities(self, activities_list):
        """Generate explanations for multiple activities"""
        results = []
        for activity_data in activities_list:
            result = self.explain_activity_prediction(activity_data)
            results.append(result)
        return results