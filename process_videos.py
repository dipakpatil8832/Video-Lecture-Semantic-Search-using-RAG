#  convert the videos in mp3 
import os 
import subprocess

files = os.listdir("videos") 

for file in files :
    # print(file)
    tutorial_number = file.split("Day _")[1].split("(")[0]
    
    file_name = file.split("_ Python Tutorial")[0]
    print(tutorial_number," ",file_name)
    
    subprocess.run(["ffmpeg", "-i",f"videos/{file}",f"audios/{tutorial_number}_{file_name}.mp3"])

