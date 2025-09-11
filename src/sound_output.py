import pythoncom, win32com.client
def speak_direction(text: str):
    pythoncom.CoInitialize()
    try:
        voice = win32com.client.Dispatch("SAPI.SpVoice")
        voice.Speak(text, 0)   # 0 = synchronous (fine, you call from worker)
    finally:
        pythoncom.CoUninitialize()
