"""Replay synthetic fixtures at microphone cadence. No network or host input."""
from pathlib import Path
import re
from statistics import median
from threading import Event
from time import perf_counter, sleep
import wave
import numpy as np
from app.voice_models import MOON, WHISPER, load_voice
from app.local_voice import StreamingTurn
from form_policy import STEPS


def clips():
    refs = {s.clip:s.words for s in STEPS}
    for path in sorted(Path("assets/fixture-audio").glob("*.wav")):
        with wave.open(str(path)) as wav:
            assert (wav.getnchannels(),wav.getsampwidth())==(1,2)
            x = np.frombuffer(wav.readframes(wav.getnframes()),dtype="<i2")
            audio = np.interp(np.arange(0,len(x),wav.getframerate()/16000),
                              np.arange(len(x)),x).astype("float32")/32768
        yield refs.get(path.stem,"Find the word "+path.stem), audio


def run(name):
    stop = Event()
    start = perf_counter()
    engine = load_voice(name,stop)
    print(name,"load ms",round(1000*(perf_counter()-start)),flush=True)
    times, correct, partials = [],0,0
    def words(text):
        return re.findall(r"\w+",text.casefold())
    try:
        for ref,x in clips():
            heard=[]
            if name in MOON:
                stream = StreamingTurn(engine)
                start = perf_counter()
                for i in range(0,len(x),512):
                    stream.push(x[i:i+512])
                    sleep(max(0,start+(i+512)/16000-perf_counter()))
                partials += stream.first_delta is not None
                start = perf_counter()
                stream.frames.put(None)
                x = stream
            else:
                start = perf_counter()
            engine.decode(x,report=lambda raw,why:heard.append(raw))
            times.append(round(1000*(perf_counter()-start)))
            correct += words(ref)==words(heard[0])
            print(ref,heard,times[-1],flush=True)
    finally:
        stop.set()
        engine.close()
    print(name,correct,len(times),median(times),max(times),partials,flush=True)


if __name__=="__main__":
    for choice in (*MOON,WHISPER):
        run(choice)
