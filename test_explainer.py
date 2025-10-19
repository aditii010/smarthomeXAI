# test_explainer.py
import sys
import os

# Add the current directory to path to import your modules
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from smart_explainer import SmartHomeExplainer

class MockLLMInterface:
    """Mock LLM interface for testing"""
    def generate_response(self, prompt):
        return "I predicted the activity of preparing a hot meal because the subject was actively moving their hands in a dynamic manner for about six seconds during the observation, indicating they were likely engaged in cooking tasks. Additionally, the stove was on for the entire time window, which further supports the idea that they were preparing food. Finally, the subject was present in the kitchen throughout the entire period, reinforcing that the activity was indeed related to meal preparation."

def test_explainer():
    """Test the explanation system with mock data"""
    
    # Create mock LLM interface
    mock_llm = MockLLMInterface()
    
    # Create explainer
    explainer = SmartHomeExplainer(mock_llm)
    
    # Test data matching your example
    test_activities = [
        {
            "activity": "preparing hot meal",
            "time_window": ["09:31:22", "09:31:38"],
            "confidence": 0.89
        },
        {
            "activity": "taking medicine", 
            "time_window": ["10:15:00", "10:15:45"],
            "confidence": 0.92
        }
    ]
    
    print("Testing SmartHome Explainer...")
    print("=" * 50)
    
    for activity in test_activities:
        result = explainer.explain_activity_prediction(activity)
        print(result['formatted_output'])
        print("=" * 50)
    
    return True

if __name__ == "__main__":
    test_explainer()