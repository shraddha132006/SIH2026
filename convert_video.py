import subprocess
import os


PROJECT_DIR = os.path.dirname(
    os.path.abspath(__file__)
)


FFMPEG_PATH = (
    r"C:\Users\shiva\AppData\Local\Microsoft\WinGet"
    r"\Packages\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe"
    r"\ffmpeg-9.0.1-full_build\bin\ffmpeg.exe"
)


INPUT_VIDEO = os.path.join(
    PROJECT_DIR,
    "processed",
    "surveillance_output.mp4"
)


OUTPUT_VIDEO = os.path.join(
    PROJECT_DIR,
    "processed",
    "surveillance_web.mp4"
)


def convert_video():

    if not os.path.exists(INPUT_VIDEO):

        print("Input video not found.")

        return False


    print("Converting video for browser playback...")


    command = [

        FFMPEG_PATH,

        "-y",

        "-i",
        INPUT_VIDEO,

        "-c:v",
        "libx264",

        "-preset",
        "fast",

        "-pix_fmt",
        "yuv420p",

        "-movflags",
        "+faststart",

        "-an",

        OUTPUT_VIDEO
    ]


    try:

        result = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )


        if result.returncode != 0:

            print(
                "FFmpeg conversion failed."
            )

            print(
                result.stderr
            )

            return False


        print(
            "Browser-compatible video created:"
        )

        print(
            OUTPUT_VIDEO
        )

        return True


    except Exception as e:

        print(
            f"FFmpeg error: {e}"
        )

        return False


if __name__ == "__main__":

    convert_video()