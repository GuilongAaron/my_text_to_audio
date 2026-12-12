import os
import torch
import torchaudio
import numpy as np
from melo import utils
from melo.models import SynthesizerTrn
from torch import nn
import librosa
import soundfile

from openvoice.mel_processing import spectrogram_torch
from openvoice.models import SynthesizerTrnTcc

# load parameters from the two models separately.
base_path = os.getcwd()
models = ["tts", "tcc"]
speakers_file_rootfolders = ["base_speakers", "default_speaker"]
speakers_filenames = ["jp.pth", "default.pth"]
config_paths = [os.path.join(base_path, "models", f"{model}", "config.json") for model in models]
checkpoint_paths = [os.path.join(base_path, "models", f"{model}", "checkpoint.pth") for model in models]
speakers_file_paths = [os.path.join(base_path, "speakers", rootfolder, filename) for rootfolder, filename in zip(speakers_file_rootfolders, speakers_filenames)]
speaker_id = 0
speaker_key = "JP"
language = "JP"


class myVoicing(nn.Module):
    def __init__(self, 
                 device="auto",
                 language="JP", 
                 use_hf=True,
                 ) -> None:
        super(myVoicing, self).__init__()

        if device == 'auto':
            device = 'cpu'
            if torch.cuda.is_available(): device = 'cuda'
            if torch.backends.mps.is_available(): device = 'mps'
        if 'cuda' in device:
            assert torch.cuda.is_available()

        hps_tts = utils.get_hparams_from_file(config_paths[0])

        num_languages = hps_tts.num_languages
        num_tones = hps_tts.num_tones
        symbols = hps_tts.symbols

        self.my_tts_model = SynthesizerTrn(
                                      n_vocab=len(symbols),  # 219
                                      spec_channels=hps_tts.data.filter_length // 2 + 1,  # 1025
                                      segment_size=hps_tts.train.segment_size // hps_tts.data.hop_length,  # 16384/512
                                      n_speakers=hps_tts.data.n_speakers,  # 256
                                      num_tones=num_tones,  # 16
                                      num_languages=num_languages,  # 10
                                      **hps_tts.model,
                                      )

        self.symbol_to_id = {s: i for i, s in enumerate(symbols)}
        self.hps_tts = hps_tts
        self.device = device

        # load state_dict
        checkpoint_dict = torch.load(checkpoint_paths[0], map_location=device)
        self.my_tts_model.load_state_dict(checkpoint_dict['model'], strict=True)
        self.my_tts_model.to(self.device)
        self.my_tts_model.eval()

        hps_tcc = utils.get_hparams_from_file(config_paths[1])
        self.my_tcc_model = SynthesizerTrnTcc(
                                        n_vocab=len(getattr(hps_tcc, 'symbols', [])),
                                        spec_channels=hps_tcc.data.filter_length // 2 + 1,
                                        n_speakers=hps_tcc.data.n_speakers,
                                        **hps_tcc.model,
                                        )
        self.hps_tcc = hps_tcc

        checkpoint_dict = torch.load(checkpoint_paths[1], map_location=device)
        self.my_tcc_model.load_state_dict(checkpoint_dict['model'], strict=True)
        self.my_tcc_model.to(self.device)
        self.my_tcc_model.eval()
        
        self.resampler = torchaudio.transforms.Resample(orig_freq=self.hps_tts.data.sampling_rate,
                                                        new_freq=self.hps_tcc.data.sampling_rate).to(device)
        
        self.src_se = torch.load(speakers_file_paths[0]).to(self.device)
        self.tgt_se = torch.load(speakers_file_paths[1]).to(self.device)
     
    def forward(self, x):

        x = self.my_tts_model(x)
        x = self.resampler(x)
        x = torch.FloatTensor(x).to(self.device)
        x = x.unsqueeze(0)
        x = self.my_tcc_model(x)
        
        return x

    def text_to_audio(self, texts="", output_path=None, device="cpu", sdp_ratio=0.2, noise_scale=0.6,
                      noise_scale_w=0.8, speed=1.0, tau=0.3):
        self.device = device
        bert, ja_bert, phones, tones, lang_ids = utils.get_text_for_tts_infer(texts, language, self.hps_tts, self.device, self.symbol_to_id)
        with torch.no_grad():
            x_tst = phones.to(device).unsqueeze(0)
            tones = tones.to(device).unsqueeze(0)
            lang_ids = lang_ids.to(device).unsqueeze(0)
            bert = bert.to(device).unsqueeze(0)
            ja_bert = ja_bert.to(device).unsqueeze(0)
            x_tst_lengths = torch.LongTensor([phones.size(0)]).to(device)
            del phones
            speakers = torch.LongTensor([speaker_id]).to(device)
            audio = self.my_tts_model.infer(
                    x_tst,
                    x_tst_lengths,
                    speakers,
                    tones,
                    lang_ids,
                    bert,
                    ja_bert,
                    sdp_ratio=sdp_ratio,
                    noise_scale=noise_scale,
                    noise_scale_w=noise_scale_w,
                    length_scale=1. / speed,
                    )[0][0, 0].data
            audio = self.resampler(audio)

            # audio = torch.FloatTensor(audio).to(self.device)
            audio = audio.unsqueeze(0)

            spec = spectrogram_torch(audio, self.hps_tcc.data.filter_length,
                                     self.hps_tcc.data.sampling_rate, 
                                     self.hps_tcc.data.hop_length, 
                                     self.hps_tcc.data.win_length,
                                     center=False).to(self.device)          

            spec_lengths = torch.LongTensor([spec.size(-1)]).to(self.device)
            audio = self.my_tcc_model.voice_conversion(spec, spec_lengths, sid_src=self.src_se,
                                                       sid_tgt=self.tgt_se,
                                                       tau=tau)[0][0, 0].data

            audio = audio.cpu().float().numpy()    

            soundfile.write(output_path, audio, self.hps_tcc.data.sampling_rate)
            return output_path

    def extractor(self, reference_speakers_path):

        audio, sr = librosa.load(reference_speakers_path, sr=self.hps_tcc.data.sampling_rate)
        audio = torch.FloatTensor(audio).to(self.device)
        audio = audio.unsqueeze(0)

        audio = spectrogram_torch(audio, self.hps_tcc.data.filter_length,
                                  self.hps_tcc.data.sampling_rate,
                                  self.hps_tcc.data.hop_length,
                                  self.hps_tcc.data.win_length,
                                  center=False).to(self.device)

        with (torch.no_grad()):
            g = self.my_tcc_model.ref_enc(audio.transpose(1, 2))

        se_save_path = reference_speakers_path + ".pth"
        g = g.unsqueeze(-1)
        torch.save(g.cpu(), se_save_path)
        self.tgt_se = g.to(self.device)

    def set_default_speaker(self):
        self.tgt_se = torch.load(speakers_file_paths[1]).to(self.device)
