# vision_module.py - ENHANCED VERSION WITH RICH XAI

import cv2
import numpy as np
import json
import datetime
import os
from typing import Dict, List, Tuple, Optional, Any
import base64
from pathlib import Path

class VisionModule:
    """
    Enhanced Vision Module with comprehensive image processing capabilities
    and rich XAI explanations for smart home automation
    """
    
    def __init__(self):
        self.supported_formats = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp']
        self.processing_history = []
        self.confidence_threshold = 0.6
        self.device_templates = self._initialize_device_templates()
        self.scene_analyzers = self._initialize_scene_analyzers()
        
    def _initialize_device_templates(self) -> Dict:
        """Initialize device recognition templates"""
        return {
            'smart_tv': {
                'keywords': ['tv', 'television', 'screen', 'display', 'samsung', 'lg', 'sony'],
                'shapes': ['rectangle', 'large_rectangle'],
                'colors': ['black', 'dark_gray'],
                'context_clues': ['remote', 'stand', 'wall_mount']
            },
            'light': {
                'keywords': ['light', 'lamp', 'bulb', 'fixture', 'chandelier', 'led'],
                'shapes': ['circle', 'cylinder', 'cone'],
                'colors': ['white', 'yellow', 'warm_white'],
                'context_clues': ['ceiling', 'wall', 'table', 'floor']
            },
            'thermostat': {
                'keywords': ['thermostat', 'temperature', 'control', 'hvac', 'nest'],
                'shapes': ['circle', 'square', 'rounded_rectangle'],
                'colors': ['white', 'beige', 'metallic'],
                'context_clues': ['wall_mounted', 'display', 'buttons']
            },
            'door': {
                'keywords': ['door', 'entrance', 'exit', 'handle', 'knob'],
                'shapes': ['rectangle', 'arch'],
                'colors': ['brown', 'white', 'black', 'wood_grain'],
                'context_clues': ['frame', 'hinges', 'lock', 'handle']
            },
            'security_camera': {
                'keywords': ['camera', 'security', 'surveillance', 'webcam', 'cctv'],
                'shapes': ['circle', 'dome', 'bullet'],
                'colors': ['black', 'white', 'metallic'],
                'context_clues': ['mounted', 'lens', 'infrared', 'motion']
            },
            'smart_speaker': {
                'keywords': ['speaker', 'alexa', 'google', 'echo', 'home'],
                'shapes': ['cylinder', 'sphere', 'cone'],
                'colors': ['black', 'white', 'gray'],
                'context_clues': ['mesh', 'lights', 'voice', 'assistant']
            },
            'robot_vacuum': {
                'keywords': ['vacuum', 'robot', 'roomba', 'clean', 'sweep'],
                'shapes': ['circle', 'disc'],
                'colors': ['black', 'white', 'silver'],
                'context_clues': ['wheels', 'sensors', 'dock', 'brush']
            }
        }
    
    def _initialize_scene_analyzers(self) -> Dict:
        """Initialize scene analysis patterns"""
        return {
            'kitchen': {
                'objects': ['refrigerator', 'stove', 'microwave', 'sink', 'counter', 'cabinet'],
                'colors': ['white', 'stainless_steel', 'wood_grain'],
                'layouts': ['galley', 'l_shape', 'island']
            },
            'living_room': {
                'objects': ['sofa', 'tv', 'coffee_table', 'lamp', 'bookshelf', 'fireplace'],
                'colors': ['warm_tones', 'neutral', 'colorful'],
                'layouts': ['centered', 'corner', 'open_concept']
            },
            'bedroom': {
                'objects': ['bed', 'nightstand', 'dresser', 'closet', 'window'],
                'colors': ['soft_tones', 'calm_colors'],
                'layouts': ['master', 'single', 'shared']
            },
            'bathroom': {
                'objects': ['toilet', 'sink', 'shower', 'bathtub', 'mirror', 'towel'],
                'colors': ['white', 'ceramic', 'glass'],
                'layouts': ['full_bath', 'half_bath', 'master_bath']
            }
        }
    
    def process_image_command(self, image_path: str, user_command: str, 
                             context: Dict = None) -> Dict:
        """
        Main entry point for image processing with command interpretation
        """
        print(f"[Vision] Processing image: {image_path}")
        print(f"[Vision] User command: {user_command}")
        
        # Load and validate image
        image = self._load_image(image_path)
        if image is None:
            return self._create_error_response(f"Could not load image: {image_path}")
        
        # Analyze the image
        analysis_result = self._analyze_image_comprehensive(image)
        
        # Interpret the command in context of the image
        command_interpretation = self._interpret_command_with_vision(
            user_command, analysis_result, context
        )
        
        # Generate rich XAI explanation
        xai_explanation = self._generate_vision_xai_explanation(
            image_path, user_command, analysis_result, command_interpretation
        )
        
        result = {
            'image_path': image_path,
            'user_command': user_command,
            'image_analysis': analysis_result,
            'command_interpretation': command_interpretation,
            'xai_explanation': xai_explanation,
            'timestamp': datetime.datetime.now().isoformat(),
            'confidence': command_interpretation.get('confidence', 0.0),
            'recommended_actions': command_interpretation.get('actions', [])
        }
        
        # Store in processing history
        self.processing_history.append(result)
        
        return result
    
    def _load_image(self, image_path: str) -> Optional[np.ndarray]:
        """Load and validate image file"""
        try:
            if not os.path.exists(image_path):
                print(f"[Vision] Image not found: {image_path}")
                return None
            
            # Check file extension
            file_ext = Path(image_path).suffix.lower()
            if file_ext not in self.supported_formats:
                print(f"[Vision] Unsupported format: {file_ext}")
                return None
            
            # Load image
            image = cv2.imread(image_path)
            if image is None:
                print(f"[Vision] Failed to read image: {image_path}")
                return None
            
            print(f"[Vision] Image loaded successfully: {image.shape}")
            return image
            
        except Exception as e:
            print(f"[Vision] Error loading image: {e}")
            return None
    
    def _analyze_image_comprehensive(self, image: np.ndarray) -> Dict:
        """Comprehensive image analysis with multiple techniques"""
        analysis = {
            'dimensions': image.shape,
            'devices_detected': [],
            'room_type': 'unknown',
            'lighting_conditions': 'unknown',
            'people_detected': [],
            'objects_detected': [],
            'scene_context': {},
            'color_analysis': {},
            'spatial_analysis': {}
        }
        
        # Device detection
        analysis['devices_detected'] = self._detect_smart_home_devices(image)
        
        # Room classification
        analysis['room_type'] = self._classify_room_type(image)
        
        # Lighting analysis
        analysis['lighting_conditions'] = self._analyze_lighting(image)
        
        # Object detection (simplified)
        analysis['objects_detected'] = self._detect_objects_simplified(image)
        
        # People detection (simplified)
        analysis['people_detected'] = self._detect_people_simplified(image)
        
        # Color analysis
        analysis['color_analysis'] = self._analyze_colors(image)
        
        # Spatial analysis
        analysis['spatial_analysis'] = self._analyze_spatial_layout(image)
        
        # Scene context
        analysis['scene_context'] = self._analyze_scene_context(analysis)
        
        return analysis
    
    def _detect_smart_home_devices(self, image: np.ndarray) -> List[Dict]:
        """Detect smart home devices in the image"""
        detected_devices = []
        
        # Convert to different color spaces for better detection
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        
        # Device detection using shape and color analysis
        for device_type, template in self.device_templates.items():
            detection_result = self._detect_device_by_template(image, gray, hsv, device_type, template)
            if detection_result['confidence'] > self.confidence_threshold:
                detected_devices.append(detection_result)
        
        return detected_devices
    
    def _detect_device_by_template(self, image: np.ndarray, gray: np.ndarray, 
                                  hsv: np.ndarray, device_type: str, template: Dict) -> Dict:
        """Detect specific device using template matching"""
        confidence = 0.0
        bounding_box = None
        detection_features = []
        
        # Shape detection
        if 'rectangle' in template['shapes']:
            rectangles = self._detect_rectangles(gray)
            if rectangles:
                confidence += 0.3
                detection_features.append('rectangular_shape_detected')
                bounding_box = rectangles[0] if rectangles else None
        
        if 'circle' in template['shapes']:
            circles = self._detect_circles(gray)
            if circles:
                confidence += 0.3
                detection_features.append('circular_shape_detected')
        
        # Color detection
        dominant_colors = self._get_dominant_colors(image)
        for expected_color in template['colors']:
            if self._color_matches(dominant_colors, expected_color):
                confidence += 0.2
                detection_features.append(f'{expected_color}_color_detected')
        
        # Context clues (simplified text/pattern detection)
        context_score = self._detect_context_clues(image, template['context_clues'])
        confidence += context_score * 0.3
        
        return {
            'device_type': device_type,
            'confidence': min(confidence, 1.0),
            'bounding_box': bounding_box,
            'detection_features': detection_features,
            'location_in_image': self._estimate_device_location(bounding_box, image.shape)
        }
    
    def _detect_rectangles(self, gray: np.ndarray) -> List[Tuple]:
        """Detect rectangular shapes in grayscale image"""
        try:
            # Edge detection
            edges = cv2.Canny(gray, 50, 150, apertureSize=3)
            
            # Find contours
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            rectangles = []
            for contour in contours:
                # Approximate contour to polygon
                epsilon = 0.02 * cv2.arcLength(contour, True)
                approx = cv2.approxPolyDP(contour, epsilon, True)
                
                # If polygon has 4 vertices, it might be a rectangle
                if len(approx) == 4:
                    area = cv2.contourArea(contour)
                    if area > 1000:  # Filter small shapes
                        x, y, w, h = cv2.boundingRect(contour)
                        rectangles.append((x, y, w, h))
            
            return rectangles[:5]  # Return top 5 rectangles
            
        except Exception as e:
            print(f"[Vision] Rectangle detection error: {e}")
            return []
    
    def _detect_circles(self, gray: np.ndarray) -> List[Tuple]:
        """Detect circular shapes in grayscale image"""
        try:
            # Use HoughCircles to detect circles
            circles = cv2.HoughCircles(
                gray, cv2.HOUGH_GRADIENT, 1, 20,
                param1=50, param2=30, minRadius=10, maxRadius=200
            )
            
            if circles is not None:
                circles = np.round(circles[0, :]).astype("int")
                return [(x, y, r) for x, y, r in circles[:5]]  # Return top 5 circles
            
            return []
            
        except Exception as e:
            print(f"[Vision] Circle detection error: {e}")
            return []
    
    def _get_dominant_colors(self, image: np.ndarray, k: int = 5) -> List[Tuple]:
        """Extract dominant colors from image"""
        try:
            # Reshape image to be a list of pixels
            data = image.reshape((-1, 3))
            data = np.float32(data)
            
            # Apply k-means clustering
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
            _, labels, centers = cv2.kmeans(data, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
            
            # Convert back to uint8
            centers = np.uint8(centers)
            
            return [tuple(color) for color in centers]
            
        except Exception as e:
            print(f"[Vision] Color extraction error: {e}")
            return [(128, 128, 128)]  # Default gray
    
    def _color_matches(self, dominant_colors: List[Tuple], expected_color: str) -> bool:
        """Check if expected color matches any dominant colors"""
        color_ranges = {
            'black': [(0, 0, 0), (50, 50, 50)],
            'white': [(200, 200, 200), (255, 255, 255)],
            'gray': [(100, 100, 100), (180, 180, 180)],
            'red': [(0, 0, 150), (100, 100, 255)],
            'blue': [(150, 0, 0), (255, 100, 100)],
            'green': [(0, 150, 0), (100, 255, 100)],
            'yellow': [(0, 200, 200), (100, 255, 255)],
            'brown': [(42, 80, 165), (88, 140, 200)]
        }
        
        if expected_color not in color_ranges:
            return False
        
        min_color, max_color = color_ranges[expected_color]
        
        for color in dominant_colors:
            b, g, r = color
            if (min_color[0] <= b <= max_color[0] and 
                min_color[1] <= g <= max_color[1] and 
                min_color[2] <= r <= max_color[2]):
                return True
        
        return False
    
    def _detect_context_clues(self, image: np.ndarray, context_clues: List[str]) -> float:
        """Detect context clues in the image (simplified)"""
        # This is a simplified implementation
        # In a real system, you would use OCR, object detection, etc.
        score = 0.0
        
        # Analyze image properties for context clues
        height, width = image.shape[:2]
        
        for clue in context_clues:
            if clue == 'wall_mounted' and height > width:
                score += 0.2
            elif clue == 'ceiling' and np.mean(image[:50, :]) > 200:  # Bright top
                score += 0.2
            elif clue == 'floor' and np.mean(image[-50:, :]) < 100:  # Dark bottom
                score += 0.2
        
        return min(score, 1.0)
    
    def _estimate_device_location(self, bounding_box: Optional[Tuple], image_shape: Tuple) -> str:
        """Estimate device location within the image"""
        if not bounding_box:
            return "unknown"
        
        img_height, img_width = image_shape[:2]
        x, y, w, h = bounding_box
        center_x = x + w // 2
        center_y = y + h // 2
        
        horiz = "left" if center_x < img_width / 3 else "right" if center_x > 2 * img_width / 3 else "center"
        vert = "top" if center_y < img_height / 3 else "bottom" if center_y > 2 * img_height / 3 else "middle"
        
        return f"{vert}-{horiz}"
    
    def _classify_room_type(self, image: np.ndarray) -> str:
        """Classify the room type based on detected objects/colors/layouts"""
        # Simplified: use dominant colors + shapes
        dominant_colors = self._get_dominant_colors(image)
        
        # Naive heuristic
        if any(self._color_matches(dominant_colors, c) for c in ['white', 'stainless_steel']):
            return "kitchen"
        elif any(self._color_matches(dominant_colors, c) for c in ['brown', 'wood_grain']):
            return "living_room"
        elif any(self._color_matches(dominant_colors, c) for c in ['soft_tones']):
            return "bedroom"
        else:
            return "unknown"
    
    def _analyze_lighting(self, image: np.ndarray) -> str:
        """Analyze brightness and lighting condition"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        mean_brightness = np.mean(gray)
        
        if mean_brightness > 180:
            return "bright"
        elif mean_brightness > 100:
            return "moderate"
        else:
            return "dim"
    
    def _detect_objects_simplified(self, image: np.ndarray) -> List[str]:
        """Simplified object detection placeholder"""
        # In a real system, you'd use YOLO/Mask-RCNN
        return ["rectangular_object", "circular_object"]
    
    def _detect_people_simplified(self, image: np.ndarray) -> List[Dict]:
        """Simplified people detection placeholder"""
        # A real system would use face/body detection
        return [{"id": 1, "location": "center", "confidence": 0.75}]
    
    def _analyze_colors(self, image: np.ndarray) -> Dict:
        """Return summary of color distribution"""
        dominant_colors = self._get_dominant_colors(image, k=3)
        return {
            "dominant_colors_bgr": dominant_colors,
            "num_colors": len(dominant_colors)
        }
    
    def _analyze_spatial_layout(self, image: np.ndarray) -> Dict:
        """Basic spatial layout analysis"""
        h, w = image.shape[:2]
        return {
            "image_center": (w // 2, h // 2),
            "layout_type": "approximate_open_space" if w > h else "compact"
        }
    
    def _analyze_scene_context(self, analysis: Dict) -> Dict:
        """Generate contextual scene analysis based on detections"""
        context = {}
        if analysis['room_type'] == "living_room":
            context["activity"] = "entertainment or relaxation"
        elif analysis['room_type'] == "kitchen":
            context["activity"] = "cooking or dining"
        elif analysis['room_type'] == "bedroom":
            context["activity"] = "resting or sleeping"
        elif analysis['room_type'] == "bathroom":
            context["activity"] = "hygiene"
        else:
            context["activity"] = "uncertain"
        return context
    
    def _interpret_command_with_vision(self, command: str, analysis: Dict, context: Dict = None) -> Dict:
        """Interpret user command given image analysis"""
        command_lower = command.lower()
        matched_device = None
        
        for device in analysis['devices_detected']:
            if device['device_type'] in command_lower:
                matched_device = device
                break
        
        confidence = matched_device['confidence'] if matched_device else 0.4
        actions = []
        if matched_device and "on" in command_lower:
            actions.append({"action": "turn_on", "device": matched_device['device_type']})
        elif matched_device and "off" in command_lower:
            actions.append({"action": "turn_off", "device": matched_device['device_type']})
        
        return {
            "matched_device": matched_device,
            "confidence": confidence,
            "actions": actions
        }
    
    def _generate_vision_xai_explanation(self, image_path: str, command: str,
                                         analysis: Dict, interpretation: Dict) -> str:
        """Generate rich natural language explanation"""
        explanation = []
        explanation.append(f"Processed image: {Path(image_path).name}")
        explanation.append(f"User command: '{command}'")
        
        # Device detection explanation
        if interpretation.get("matched_device"):
            dev = interpretation["matched_device"]
            explanation.append(
                f"Detected {dev['device_type']} with {dev['confidence']*100:.1f}% confidence "
                f"using features: {', '.join(dev['detection_features'])} "
                f"at location {dev['location_in_image']}."
            )
        else:
            explanation.append("No device matched the command directly; fallback to contextual reasoning.")
        
        # Room + scene context
        explanation.append(f"Room type classified as: {analysis['room_type']}")
        explanation.append(f"Lighting condition: {analysis['lighting_conditions']}")
        explanation.append(f"Scene context suggests: {analysis['scene_context'].get('activity', 'unknown')}")
        
        # Action interpretation
        if interpretation['actions']:
            explanation.append(f"Recommended action(s): {interpretation['actions']}")
        else:
            explanation.append("No clear actionable command identified.")
        
        return " | ".join(explanation)
    
    def _create_error_response(self, message: str) -> Dict:
        """Standardized error response"""
        return {
            "error": True,
            "message": message,
            "timestamp": datetime.datetime.now().isoformat()
        }
