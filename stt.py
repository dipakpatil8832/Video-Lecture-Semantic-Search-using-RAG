import whisper

model = whisper.load_model("large-v2")

result = model.transcribe(audio = "audios/4_Our First Python Program .mp3", language = "hi", task ="translate" )