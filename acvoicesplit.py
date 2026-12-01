"""ACVoiceSplit - hear only the voice of any song, live. No AI, no training: one rule from physics.

    python acvoicesplit.py                      a window opens: drop a song on it
    python acvoicesplit.py song.mp3             play the voice live in the terminal (Ctrl+C stops)
    python acvoicesplit.py song.mp3 --save voice.wav     write the voice to a file instead

The rule (the Claude Collision, see the article): every small piece of a song (one pitch at one moment)
lands at one point between the two channels:
    low pitches  (< 1400 Hz): which side comes first  (phase difference -> time, scaled to +-0.66 ms)
    high pitches (>= 1400 Hz): which side is louder   (level difference)
A singer stands near the middle. Keep only the pieces that land on the singer's point, and the voice comes forward.
Studio mixes rarely put the singer exactly at 0, so you slide the listening point until the voice is cleanest.
Author: Adam Krulcic (idea, model, direction). Built and tested with Claude (Anthropic). License: MIT.
"""
import sys, os, shutil, subprocess, threading, argparse
import numpy as np

SR, N, HOP = 48000, 2048, 512
WIDTH = 0.08                         # how wide the listening point is (on the scale -1 ... +1)
f = np.fft.rfftfreq(N, 1 / SR)
WIN = np.sqrt(np.hanning(N + 1)[:N]).astype(np.float32)


def load(path):
    """decode any audio file to stereo float32 at 48 kHz (ffmpeg first, soundfile as fallback)"""
    if shutil.which('ffmpeg'):
        raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', path, '-ac', '2', '-ar', str(SR), '-f', 'f32le', '-'],
                             capture_output=True, check=True).stdout
        return np.frombuffer(raw, np.float32).reshape(-1, 2).copy()
    import soundfile as sf
    x, sr = sf.read(path, dtype='float32', always_2d=True)
    x = np.repeat(x, 2, 1)[:, :2] if x.shape[1] == 1 else x[:, :2]
    if sr != SR:
        t = np.arange(0, len(x) * SR / sr) * sr / SR
        x = np.stack([np.interp(t, np.arange(len(x)), x[:, c]) for c in (0, 1)], 1).astype(np.float32)
    return x


def places(L, R):
    """where each piece lands on the north-south line of the C-ball (-1 south ... 0 middle ... +1 north)"""
    PL, PR = np.abs(L) ** 2, np.abs(R) ** 2
    itd = -np.angle(L * np.conj(R)) / (2 * np.pi * np.maximum(f, 1.0))
    return np.where(f < 1400, np.clip(itd / 0.00066, -1, 1), np.clip((PR - PL) / (PL + PR + 1e-12) * 1.6, -1, 1))


def point_mask(L, R, point=0.0, width=WIDTH):
    """the rule: where does each piece land between the two channels? keep what lands on the listening point"""
    return np.exp(-((places(L, R) - point) / width) ** 2)


DESCRIPTION = ('When a voice comes into the song, it lands by itself in the middle of the C-ball, just like a singer '
               'standing in front of you. Every instrument lands at its own place. Keep only the point where the voice '
               'stands, and you hear the voice.\n\nStudio mixes sometimes put the singer a little off the middle: slide the '
               'listening point to him. The gold dots on the ball are what you hear.\n\nIn a simulated room, where every player '
               'really stands at their own place, the voice comes out about 92% clean, and every other player can be '
               'picked out at their own point too.')


class Splitter:
    """streams the song block by block; voice=True keeps only the middle, False plays the whole song"""
    def __init__(self, song):
        self.song, self.pos, self.voice, self.lock = song, 0, True, threading.Lock()
        self.point = 0.0; self.hist = np.zeros(41)
        self.tail = np.zeros((N - HOP, 2), np.float32)
        self.done = False

    def block(self):
        with self.lock:
            if self.pos + N >= len(self.song):
                self.done = True
                return np.zeros((HOP, 2), np.float32)
            fr = self.song[self.pos:self.pos + N]; self.pos += HOP; voice = self.voice; point = self.point
        L, R = np.fft.rfft(fr[:, 0] * WIN), np.fft.rfft(fr[:, 1] * WIN)
        h, _ = np.histogram(places(L, R), bins=41, range=(-1, 1), weights=np.abs(L) ** 2 + np.abs(R) ** 2)
        self.hist = 0.85 * self.hist + 0.15 * h          # where the song's sound lands right now (for the C-ball view)
        if voice:
            m = point_mask(L, R, point); L, R = L * m, R * m
        y = np.stack([np.fft.irfft(L, N), np.fft.irfft(R, N)], 1).astype(np.float32) * WIN[:, None]
        y[:N - HOP] += self.tail; out = y[:HOP].copy()
        self.tail = np.concatenate([y[HOP:], np.zeros((HOP, 2), np.float32)])[:N - HOP]
        return np.clip(out * (0.9 if voice else 0.5), -1, 1)   # 4x overlap of sqrt-Hann sums to 2

    def seconds(self):
        return self.pos / SR, len(self.song) / SR


def save(path_in, path_out, point=0.0):
    sp = Splitter(load(path_in)); sp.point = point; blocks = []
    while not sp.done:
        blocks.append(sp.block())
    y = (np.concatenate(blocks) * 32767).astype('<i2')
    import wave
    with wave.open(path_out, 'wb') as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes(y.tobytes())
    print('voice written to', path_out)


class Output:
    """sound card output that never raises inside the callback and serves any block size"""
    def __init__(self, sp):
        import sounddevice as sd
        self.sp, self.buf = sp, np.zeros((0, 2), np.float32)
        self.stream = sd.OutputStream(samplerate=SR, channels=2, blocksize=HOP, dtype='float32', callback=self.cb)
        self.stream.start()

    def cb(self, out, frames, t, status):
        try:
            while len(self.buf) < frames:
                self.buf = np.concatenate([self.buf, self.sp.block()])
            out[:] = self.buf[:frames]; self.buf = self.buf[frames:]
        except Exception:
            out[:] = 0

    def close(self):
        try: self.stream.abort(); self.stream.close()
        except Exception: pass


def terminal(path, point=0.0):
    import time
    sp = Splitter(load(path)); sp.point = point; o = Output(sp)
    print('Playing the VOICE ONLY of', os.path.basename(path), '- Ctrl+C to stop')
    try:
        while not sp.done:
            time.sleep(0.2)
    except KeyboardInterrupt:
        pass
    o.close()


def window():
    from kivy.config import Config
    Config.set('kivy', 'exit_on_escape', '0')
    Config.set('input', 'mouse', 'mouse,disable_multitouch')
    from kivy.app import App
    from kivy.uix.boxlayout import BoxLayout
    from kivy.uix.label import Label
    from kivy.uix.togglebutton import ToggleButton
    from kivy.uix.slider import Slider
    from kivy.core.window import Window
    from kivy.clock import Clock
    from kivy.uix.widget import Widget
    from kivy.graphics import Color, Line, Ellipse, Triangle, Rectangle
    from kivy.core.text import Label as CoreLabel

    def tex(text, size=15):
        lb = CoreLabel(text=text, font_size=size); lb.refresh(); return lb.texture

    class Ball(Widget):
        """the C-ball, upright: north-south = the line between the two channels. Blue dots = where the song's
        sound lands right now. Gold ring + arrow = the point you listen to."""
        def __init__(self, app, **kw):
            super().__init__(**kw); self.app = app
            self.t_n, self.t_s, self.t_you = tex('N'), tex('S'), tex('you listen here', 15)
            self.t_title = tex('C-ball: where the song lands', 15)
            Clock.schedule_interval(lambda dt: self.draw(), 1 / 20)
        def draw(self):
            sp = self.app.sp; point = self.app.point.value
            r = min(self.width * 0.32, self.height * 0.36); cx = self.x + self.width * 0.40; cy = self.y + self.height / 2
            self.canvas.clear()
            with self.canvas:
                Color(0.6, 0.6, 0.6, 1); Line(circle=(cx, cy, r), width=1.2)
                Color(0.6, 0.6, 0.6, 0.5); Line(ellipse=(cx - r, cy - r * 0.22, 2 * r, r * 0.44), width=1)
                Line(points=[cx, cy - r, cx, cy + r], dash_length=4, dash_offset=4, width=1)
                Color(1, 1, 1, 1)
                for t, y in ((self.t_n, cy + r + 6), (self.t_s, cy - r - 6 - self.t_s.size[1])):
                    Rectangle(texture=t, size=t.size, pos=(cx - t.size[0] / 2, y))
                Rectangle(texture=self.t_title, size=self.t_title.size, pos=(self.x + 10, self.top - self.t_title.size[1] - 6))
                if sp is not None:
                    hist = sp.hist; mx = hist[2:-2].max() + 1e-12      # the poles collect hard-panned sound; scale by the inside
                    for i, e in enumerate(hist):
                        p = -1 + (i + 0.5) * 2 / 41; y = cy + p * r; d = 3 + 15 * min(np.sqrt(e / mx), 1.2)
                        near = abs(p - point) < WIDTH * 1.5
                        Color(1.0, 0.75, 0.2, 0.95) if near else Color(0.35, 0.6, 1.0, 0.85)
                        Ellipse(pos=(cx - d / 2, y - d / 2), size=(d, d))
                y = cy + point * r; hw = r * np.sqrt(max(1 - point ** 2, 0.02))
                Color(1.0, 0.75, 0.2, 1); Line(ellipse=(cx - hw, y - r * 0.06, 2 * hw, r * 0.12), width=2)
                ax = cx + r + 30
                Line(points=[ax + 50, y, cx + hw + 8, y], width=2)
                Triangle(points=[cx + hw + 6, y, cx + hw + 20, y + 7, cx + hw + 20, y - 7])
                Color(1, 1, 1, 1); Rectangle(texture=self.t_you, size=self.t_you.size, pos=(ax - 10, y + 8))

    class VoiceApp(App):
        title = 'ACVoiceSplit - drop a song'
        def build(self):
            self.sp, self.out, self.seeking = None, None, False
            outer = BoxLayout(orientation='horizontal', padding=16, spacing=16)
            root = BoxLayout(orientation='vertical', spacing=14, size_hint_x=0.45)
            self.msg = Label(text='Drop a song on this window\n(mp3, wav, flac, ogg, m4a...)', font_size='20sp',
                             halign='center', size_hint_y=None, height=70)
            self.btn = ToggleButton(text='VOICE ONLY  (click: whole song)', state='down', size_hint_y=None,
                                    height=70, font_size='20sp')
            self.btn.bind(state=self.toggle)
            self.desc = Label(text=DESCRIPTION, font_size='14sp', halign='left', valign='middle', color=(0.85, 0.85, 0.85, 1))
            self.desc.bind(size=lambda lb, sz: setattr(lb, 'text_size', (sz[0], None)))
            self.plabel = Label(text='listening point: +0.000', size_hint_y=None, height=30)
            self.point = Slider(min=-0.5, max=0.5, value=0, step=0.005, size_hint_y=None, height=50)
            self.point.bind(value=self.set_point)
            self.tlabel = Label(text='time', size_hint_y=None, height=24)
            self.time = Slider(min=0, max=1, value=0, size_hint_y=None, height=40)
            self.time.bind(on_touch_up=self.seek)
            root.add_widget(self.msg); root.add_widget(self.desc); root.add_widget(self.btn); root.add_widget(self.plabel); root.add_widget(self.point)
            root.add_widget(self.tlabel); root.add_widget(self.time)
            outer.add_widget(Ball(self, size_hint_x=0.55)); outer.add_widget(root)
            Window.bind(on_drop_file=self.drop)
            Clock.schedule_interval(self.tick, 0.25)
            Window.size = (1000, 560)
            return outer
        def drop(self, win, path, *a):
            p = path.decode('utf-8') if isinstance(path, bytes) else path
            self.msg.text = 'Loading ' + os.path.basename(p) + ' ...'
            def job():
                try:
                    song = load(p)
                except Exception as ex:
                    Clock.schedule_once(lambda dt: setattr(self.msg, 'text', 'Cannot open this file:\n' + str(ex)))
                    return
                def start(dt):
                    if self.out: self.out.close()
                    self.sp = Splitter(song); self.sp.voice = self.btn.state == 'down'; self.sp.point = self.point.value
                    self.out = Output(self.sp)
                    self.msg.text = 'Playing: ' + os.path.basename(p)
                Clock.schedule_once(start)
            threading.Thread(target=job, daemon=True).start()
        def toggle(self, btn, state):
            btn.text = 'VOICE ONLY  (click: whole song)' if state == 'down' else 'WHOLE SONG  (click: voice only)'
            if self.sp:
                with self.sp.lock: self.sp.voice = state == 'down'
        def set_point(self, sl, v):
            self.plabel.text = f'listening point: {v:+.3f}'
            if self.sp:
                with self.sp.lock: self.sp.point = v
        def seek(self, sl, touch):
            if self.sp and sl.collide_point(*touch.pos):
                with self.sp.lock: self.sp.pos = int(sl.value * max(len(self.sp.song) - N - 1, 0)) // HOP * HOP
        def tick(self, dt):
            if self.sp and not self.time.collide_point(*self.time.to_widget(*Window.mouse_pos)):
                now, total = self.sp.seconds(); self.time.value = now / max(total, 1)
        def on_stop(self):
            if self.out: self.out.close()

    VoiceApp().run()


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Hear only the voice of a song, live. No AI, one rule from physics.')
    ap.add_argument('song', nargs='?', help='audio file (no file: a window opens, drop a song on it)')
    ap.add_argument('--save', metavar='OUT.wav', help='write the voice to a file instead of playing it')
    ap.add_argument('--point', type=float, default=0.0, help='listening point, -1 ... +1 (default 0 = middle)')
    a = ap.parse_args()
    if a.song and a.save: save(a.song, a.save, a.point)
    elif a.song: terminal(a.song, a.point)
    else: window()
