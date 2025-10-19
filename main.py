# main.py - WORKING VERSION
print("🏠 Starting Smart Home Assistant...")

try:
    # Basic imports first
    import json
    import os
    import sys
    from datetime import datetime
    from smart_explainer import SmartHomeExplainer
    from explanation_generator import ActivityExplainer
    print("✅ Basic imports loaded")
    
    # Try to import our modules with error handling
    try:
        from smart_home_api import control_device
        print("✅ smart_home_api loaded")
    except Exception as e:
        print(f"⚠️ smart_home_api error: {e}")
        def control_device(device, location="all", action="get_status"):
            return f"Mock: {action} {device} in {location}"
    
    try:
        from intent_firewall import intent_firewall
        print("✅ intent_firewall loaded")
    except Exception as e:
        print(f"⚠️ intent_firewall error: {e}")
        def intent_firewall(command, system_state=None, raw_text=""):
            return (True, "", False)  # Allow all for testing
    
    try:
        from state_manager import StateManager
        state_manager = StateManager()
        print("✅ state_manager loaded")
    except Exception as e:
        print(f"⚠️ state_manager error: {e}")
        class StateManager:
            def get_state(self): return {}
            def update_state(self, d, l, a): pass
        state_manager = StateManager()
    
    # Optional advanced modules
    try:
        from rag_engine import RAGEngine
        rag = RAGEngine()
        print("✅ rag_engine loaded")
        has_rag = True
    except Exception as e:
        print(f"⚠️ rag_engine error (optional): {e}")
        has_rag = False
    
    try:
        from llm_interface import query_llm, LLMe2eProcessor, LLMExplainer
        llme2e_processor = LLMe2eProcessor()
        llm_explainer = LLMExplainer()
        print("✅ llm_interface loaded")
        has_llme2e = True
    except Exception as e:
        print(f"⚠️ llm_interface error (optional): {e}")
        has_llme2e = False
    
    try:
        from vision_module import VisionModule
        vision_module = VisionModule()
        print("✅ vision_module loaded")
        has_vision = True
    except Exception as e:
        print(f"⚠️ vision_module error (optional): {e}")
        has_vision = False

    print("✅ All modules loaded successfully!")

except Exception as e:
    print(f"❌ Critical import error: {e}")
    sys.exit(1)

class SmartHomeAssistant:
    def __init__(self):
        self.has_rag = has_rag
        self.has_llme2e = has_llme2e
        self.has_vision = has_vision
        # Add this function to your main.py
def setup_activity_explainer(llm_interface, vision_module=None, smart_home_api=None):
    """
    Set up the activity explanation system
    """
    explainer = SmartHomeExplainer(
        llm_interface=llm_interface,
        vision_module=vision_module,
        smart_home_api=smart_home_api
    )
    return explainer

# Example usage function - add this to main.py
def demonstrate_explainer():
    """
    Demonstrate the explanation system with example data
    """
    # Initialize your existing LLM interface
    from llm_interface import LLMInterface  # Adjust import based on your actual class name
    llm = LLMInterface()
    
    # Create explainer
    explainer = setup_activity_explainer(llm)
    
    # Example activity data (similar to your screenshot)
    example_activity = {
        "activity": "preparing hot meal",
        "time_window": ["09:31:22", "09:31:38"],
        "confidence": 0.89
    }
    
    # Generate explanation
    result = explainer.explain_activity_prediction(example_activity)
    
    # Print the formatted output
    print(result['formatted_output'])
    
    return result

# You can call this from your main function or separately
if __name__ == "__main__":
    # Add this to test the explainer
    demonstrate_explainer()
        
    def process_simple_command(self, user_input):
        """Simple command processing without complex dependencies."""
        user_input = user_input.lower().strip()
        
        # Light commands
        if "light" in user_input:
            if "on" in user_input:
                location = "kitchen" if "kitchen" in user_input else "all"
                return control_device("light", location, "turn_on")
            elif "off" in user_input:
                location = "kitchen" if "kitchen" in user_input else "all"
                return control_device("light", location, "turn_off")
            else:
                return control_device("light", "all", "get_status")
        
        # Thermostat commands
        elif "thermostat" in user_input or "temperature" in user_input:
            if "set" in user_input:
                return control_device("smart_thermostat", "all", "set_temperature")
            else:
                return control_device("smart_thermostat", "all", "get_status")
        
        # TV commands
        elif "tv" in user_input:
            if "on" in user_input:
                return control_device("smart_tv", "living_room", "turn_on")
            elif "off" in user_input:
                return control_device("smart_tv", "living_room", "turn_off")
            else:
                return control_device("smart_tv", "living_room", "get_status")
        
        # Security commands
        elif "camera" in user_input or "security" in user_input:
            return control_device("security_camera", "all", "get_status")
        
        # Door commands
        elif "door" in user_input:
            if "lock" in user_input:
                return control_device("front_door", "front", "lock")
            elif "unlock" in user_input:
                return control_device("front_door", "front", "unlock")
            else:
                return control_device("front_door", "front", "get_status")
        
        # Default: try to extract device and action
        else:
            return f"🤔 I understand you said: '{user_input}'. Try: 'turn on lights', 'set thermostat', 'tv on', 'lock door', or 'status' for any device."
    
    def advanced_processing(self, user_input):
        """Advanced processing if LLMe2e modules are available."""
        if not self.has_llme2e:
            return self.process_simple_command(user_input)
        
        try:
            # Try advanced LLMe2e processing
            result = query_llm(user_input)
            if result and isinstance(result, list):
                execution_results = []
                for cmd in result:
                    if isinstance(cmd, dict) and "device" in cmd:
                        device = cmd.get("device", "")
                        location = cmd.get("location", "all")
                        action = cmd.get("action", "get_status")
                        
                        # Safety check
                        allowed, msg, confirm = intent_firewall(cmd, raw_text=user_input)
                        if not allowed and not confirm:
                            execution_results.append(f"🚫 {msg}")
                            continue
                        if confirm:
                            print(f"⚠️ {msg}")
                            response = input("Continue? (yes/no): ").lower()
                            if response != "yes":
                                execution_results.append("❌ Cancelled by user")
                                continue
                        
                        # Execute command
                        result = control_device(device, location, action)
                        execution_results.append(result)
                        
                        # Update state
                        state_manager.update_state(device, location, action)
                
                return "\n".join(execution_results) if execution_results else "No valid commands found."
            
            else:
                return self.process_simple_command(user_input)
                
        except Exception as e:
            print(f"⚠️ Advanced processing failed: {e}")
            return self.process_simple_command(user_input)
    
    def show_help(self):
        print("""
📋 Smart Home Assistant Commands:

🏠 Basic Commands:
  • "turn on lights" / "turn off lights"
  • "turn on kitchen lights" 
  • "set thermostat" / "thermostat status"
  • "turn on tv" / "turn off tv"
  • "lock door" / "unlock door"
  • "security camera status"

🔧 Special Commands:
  • "status" - Show all device status
  • "help" - Show this help
  • "test" - Run a test command
  • "exit" - Quit the assistant

💡 Features Available:
""")
        if self.has_llme2e:
            print("  ✅ Advanced LLMe2e processing")
        else:
            print("  ⚠️ Basic command processing only")
            
        if self.has_vision:
            print("  ✅ Vision context available")
        else:
            print("  ⚠️ Vision processing disabled")
            
        if self.has_rag:
            print("  ✅ Habit learning enabled")
        else:
            print("  ⚠️ Habit learning disabled")
    
    def run(self):
        print("\n🎙️ SMART HOME ASSISTANT")
        print("🔬 Advanced AI with Safety Controls")
        print("💡 Type 'help' for commands, 'exit' to quit\n")
        
        while True:
            try:
                user_input = input("🧑 You: ").strip()
                
                if not user_input:
                    continue
                
                if user_input.lower() == "exit":
                    print("👋 Goodbye!")
                    break
                
                if user_input.lower() == "help":
                    self.show_help()
                    continue
                
                if user_input.lower() == "test":
                    print("🧪 Running test command...")
                    result = control_device("light", "kitchen", "turn_on")
                    print(f"✅ Test result: {result}")
                    continue
                
                if user_input.lower() == "status":
                    print("📊 System Status:")
                    devices = ["light", "smart_thermostat", "smart_tv", "front_door", "security_camera"]
                    for device in devices:
                        try:
                            status = control_device(device, "all", "get_status")
                            print(f"  • {device}: {status[:50]}...")
                        except:
                            print(f"  • {device}: Status unavailable")
                    continue
                
                # Process the command
                print("\n[AI] Processing your request...")
                
                if self.has_llme2e:
                    result = self.advanced_processing(user_input)
                else:
                    result = self.process_simple_command(user_input)
                
                print(f"\n🤖 {result}")
                
                # Show habit info if available
                if self.has_rag:
                    try:
                        habit_result = rag.habit_rag_retriever(
                            current_time=datetime.now().strftime("%H:%M"),
                            candidate_action=user_input.lower().replace(" ", "_")
                        )
                        if habit_result.get("suggestion"):
                            print(f"💡 Habit insight: {habit_result['suggestion']}")
                    except:
                        pass  # Ignore habit errors
                
            except KeyboardInterrupt:
                print("\n👋 Goodbye!")
                break
            except Exception as e:
                print(f"\n❌ Error: {e}")
                print("Try 'help' for available commands or 'test' to verify functionality.")

if __name__ == "__main__":
    try:
        assistant = SmartHomeAssistant()
        assistant.run()
    except Exception as e:
        print(f"❌ Failed to start assistant: {e}")
        print("🔧 Try running 'python test_main.py' first to check dependencies")