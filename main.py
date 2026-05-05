import vision
import speech
import time

def start_saras_ai():
    eye = vision.SarasVision()
    voice = speech.SarasSpeech()
    
    print("🚀 SARAS AI Vision & Speech Online")
    voice.speak("I can see now. I will describe my surroundings.")

    last_speech_time = 0
    
    try:
        while True:
            frame, labels = eye.get_description()
            
            # عرض الكاميرا مع المربعات (اختياري)
            if frame is not None:
                cv2.imshow("SARAS Perception", frame)

            # إذا رأى شيئاً جديداً ونطق منذ أكثر من 5 ثوانٍ (لتجنب الإزعاج)
            if labels and (time.time() - last_speech_time > 5):
                unique_objects = list(set(labels)) # حذف التكرار
                description = "I can see " + ", and ".join(unique_objects)
                
                print(f"🤖 {description}")
                voice.speak(description)
                last_speech_time = time.time()

            if cv2.waitKey(1) & 0xFF == ord('q'): break
            
    except Exception as e:
        print(f"Error: {e}")
    finally:
        cv2.destroyAllWindows()

if __name__ == "__main__":
    start_saras_ai()