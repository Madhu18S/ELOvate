import os
import yt_dlp
url = "https://youtube.com/shorts/nLUAC87gp_I?si=PtVgwmaS12EHhMK-"

output_folder = "videos"
filename = "try2.mp4"   
ydl_opts = {
    "format": "mp4",
    "outtmpl": os.path.join(output_folder, filename)
}

with yt_dlp.YoutubeDL(ydl_opts) as ydl:
    ydl.download([url])
