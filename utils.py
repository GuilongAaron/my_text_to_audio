import pygame
import time
from typing import List
import re


def play_audio(file_path):
    if pygame.mixer.music.get_busy():
        pygame.mixer.music.queue(file_path)
    else:
        pygame.mixer.music.load(file_path)
    pygame.mixer.music.play()
    while pygame.mixer.music.get_busy():
        pygame.time.Clock().tick(0.5)
    pygame.mixer.music.unload()


def process_queue_A(function_A, input_queue, output_queue):
    while True:
        data = input_queue.get()
        if data is None:  # 退出信号
            break
        result = function_A(*data)
        output_queue.put(result)
        input_queue.task_done()


def process_queue_B(function_B, output_queue):
    while True:
        data = output_queue.get()
        if data is None:  # 退出信号
            break
        function_B(data)
        # final_queue.put(result)
        output_queue.task_done()


def text_split_to_list(text, min_len=8) -> List:

    text = re.sub('[。！？；]', '.', text)
    text = re.sub('[，]', ',', text)
    # 将文本中的换行符、空格和制表符替换为空格
    text = re.sub('[\n\t ]+', ' ', text)
    # 在标点符号后添加一个空格
    text = re.sub('([,.!?;])', r'\1 $#!', text)
    # 分隔句子并去除前后空格
    # sentences = [s.strip() for s in re.split('(。|！|？|；)', text)]
    sentences = [s.strip() for s in text.split('$#!')]
    if len(sentences[-1]) == 0: del sentences[-1]

    new_sentences = []
    new_sent = []
    count_len = 0
    for ind, sent in enumerate(sentences):
        new_sent.append(sent)
        count_len += len(sent)
        if count_len > min_len or ind == len(sentences) - 1:
            count_len = 0
            new_sentences.append(' '.join(new_sent))
            new_sent = []
    return merge_short_sentences(new_sentences)


def merge_short_sentences(sens: List[str]) -> List[str]:

    """
    Avoid short sentences by merging them with the following sentence.
    """
    sens_out = []
    for s in sens:
        # If the previous sentense is too short, merge them with
        # the current sentence.
        if len(sens_out) > 0 and len(sens_out[-1]) <= 2:
            sens_out[-1] = sens_out[-1] + " " + s
        else:
            sens_out.append(s)
    try:
        if len(sens_out[-1]) <= 2:
            sens_out[-2] = sens_out[-2] + " " + sens_out[-1]
            sens_out.pop(-1)
    except IndexError as e:
        print(f"{e} error occurred.")
    return sens_out
