import google.generativeai as genai
import speech

class SarasAI:
    def __init__(self, api_key):
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel('gemini-pro')
        self.voice = speech.SarasVoice()

    def ask_saras(self, question):
        if question == "": return
        
        try:
            print(f"🤔 Thinking about: {question}")
            response = self.model.generate_content(question)
            answer = response.text
            
            # الروبوت يرد عليك صوتياً
            self.voice.speak(answer)
            return answer
        except Exception as e:
            return "I am having trouble connecting to my AI brain." 