FROM python:3.12

COPY requirements.txt requirements.txt

RUN apt-get update && apt-get install -y libgl1 libsm6 libxext6 ffmpeg

RUN python3 -m pip install --upgrade pip && python3 -m pip install -r requirements.txt
RUN pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128

WORKDIR /app

COPY main.py main.py

ENTRYPOINT ["python3", "main.py", "--use_audio", "True", "--use_video", "True", "--use_fusion", "True", "--use_regression", "True"]