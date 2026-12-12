import sys, os
import torch
from myVoicing import myVoicing
from utils import play_audio, process_queue_A, process_queue_B, text_split_to_list
import pygame
import queue
import threading

base_path = os.getcwd()
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
# messages = [
#     "こちらは、防災訓練のテストです。",
#     "火事が発生しました。"
#     "繰り返し、火事が発生しました。"
# ]
messages = (
    "こちらは、防災訓練のテストです。火事が発生しました。繰り返し、火事が発生しました。"
)
is_default = True
is_referring_speaker = False
reference_speakers_path = os.path.join(
    base_path, "speakers", "reference_speaker", "ref.mp3"
)


def main():
    global is_referring_speaker, is_default

    pygame.mixer.init()
    my_voicing_manager = myVoicing()
    texts = text_split_to_list(messages, min_len=8)
    # 创建队列
    input_queue = queue.Queue()  # que class
    output_queue = queue.Queue()  # queue class
    # final_queue = queue.Queue()  # queue class

    # when required to speak in a referenced tone from an audio file
    if is_referring_speaker:
        my_voicing_manager.extractor(reference_speakers_path)
        is_default = False

    # when required to speak in a default tone
    if is_default:
        my_voicing_manager.set_default_speaker()

    # 创建并启动线程
    thread_A = threading.Thread(
        target=process_queue_A,
        args=(my_voicing_manager.text_to_audio, input_queue, output_queue),
    )
    thread_B = threading.Thread(target=process_queue_B, args=(play_audio, output_queue))

    thread_A.start()
    thread_B.start()

    for i, message in enumerate(texts):

        output_audio_file = os.path.join(base_path, "audio", f"audio_output_{i}.wav")
        # my_voicing_manager.text_to_audio(message, output_audio_file, device)
        input_queue.put((message, output_audio_file, device))

        # print(f"Processing data while playing {output_audio_file}")
        # play_audio(output_audio_file)
        # ideally, the audio will be played while the next loop continues processing.

    # 等待所有任务完成
    input_queue.join()
    output_queue.join()

    # 发送退出信号
    input_queue.put(None)
    output_queue.put(None)

    # 等待线程结束
    thread_A.join()
    thread_B.join()

    pygame.mixer.quit()
    return 0


if __name__ == "__main__":
    sys.exit(main())
