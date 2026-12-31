"""ASCII Art: drop in an image, GIF or short video and watch it drawn in text.

Run:   python ascii_eyes.py
  or   python ascii_eyes.py picture.jpg
"""
import math
import os
import subprocess
import sys
import threading
import time
import traceback
from bisect import bisect_right

# Silence OpenCV's own console messages: this app explains problems itself.
os.environ.setdefault("OPENCV_LOG_LEVEL", "SILENT")
os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "-8")
# Keep the window sharp on Windows screens set to 125% or 150%.
os.environ.setdefault("SDL_WINDOWS_DPI_AWARENESS", "permonitorv2")

try:
    import cv2
    import numpy as np
    import pygame
    from PIL import Image, ImageOps, UnidentifiedImageError
except ImportError as error:
    print(f"\nASCII Art can't start because a package is missing: {error}\n")
    print("Install everything it needs with this command, then try again:\n")
    python = sys.executable
    if " " in python:
        python = f'& "{python}"' if os.name == "nt" else f'"{python}"'
    print(f"    {python} -m pip install pygame-ce opencv-python numpy pillow\n")
    sys.exit(1)

# ---------- SETTINGS ----------
MAX_SECONDS = 60             # longest video or GIF allowed
DETAIL = 200                 # ascii characters across the picture at the start
INTRO = 5.0                  # seconds for the "draw-in" effect
RAMP = " .:-=+*#%@"          # faint -> strong
VIVID = 0.65                 # 0 = exact colors (dim), 1 = brightest colors
FAINT_BOOST = 0.75           # below 1 = faint areas get stronger characters
LIGHT_BACKGROUND = False     # start with a white background instead of black
PLAIN_ON_BLACK = (240, 220, 205)   # character color when Color is "Plain"
PLAIN_ON_WHITE = (35, 32, 40)
HIDE_BLACKOUTS = True        # hold the last frame during short black flashes
# ------------------------------

DETAIL_STEPS = [40, 60, 80, 110, 150, 200, 260, 340]
MAX_FPS = 30                 # extra frames in 50/60 fps videos are skipped
STORE_SIZE = 800             # videos are kept in memory at this size (longest side)
IMAGE_SIZE = 2000            # same for still images
MIN_CELL = 4                 # smallest character width in pixels

IMAGE_TYPES = ("jpg jpeg jfif png gif webp bmp tif tiff avif ico tga ppm pgm "
               "jp2 psd").split()
VIDEO_TYPES = ("mp4 mkv mov avi webm m4v wmv flv mpg mpeg 3gp 3g2 mts m2ts ts "
               "ogv vob").split()
ANIMATED_FORMATS = {"GIF", "WEBP", "PNG", "AVIF"}
SUPPORTED = "Images: JPG, PNG, GIF, WebP, BMP, TIFF.  Videos: MP4, MKV, MOV, AVI, WebM."


Image.MAX_IMAGE_PIXELS = None        # allow pictures of any size


class FriendlyError(Exception):
    """A problem worth telling the user about: what happened, and what to do."""

    def __init__(self, title, advice):
        super().__init__(title)
        self.title = title
        self.advice = advice


class Cancelled(Exception):
    pass


# ======================================================================
# Loading files
# ======================================================================

def clock_text(seconds):
    seconds = round(seconds)
    return f"{seconds // 60}:{seconds % 60:02d}"


def shorten(name, limit=44):
    if len(name) <= limit:
        return name
    return name[:limit - 14] + "…" + name[-13:]


def strength(pixels):
    """How much each pixel should stand out from a black background.

    Plain brightness makes strong blues and reds almost invisible, so this
    also counts the strongest color channel.
    """
    gray = cv2.cvtColor(pixels, cv2.COLOR_BGR2GRAY)
    return cv2.addWeighted(gray, 0.5, pixels.max(axis=2), 0.5, 0)


def fit_size(w, h, longest):
    scale = min(1.0, longest / max(w, h))
    return max(1, round(w * scale)), max(1, round(h * scale))


class Clip:
    """A picture, GIF or video, ready to be drawn. Pixels are BGR or BGRA."""

    def __init__(self, name):
        self.name = name
        self.frames = []         # compressed frames, or one array for a still
        self.times = []          # when each frame starts, in seconds
        self.duration = 0.0
        self.box = None          # crop as (y0, y1, x0, x1), or None
        self.hold = []           # frame to really show for each frame
        self.on_black = self.on_white = (0, 255)     # contrast range for each
        self.notice = None
        self._cache = (None, None)

    @property
    def moving(self):
        return len(self.frames) > 1

    def add(self, pixels, start):
        """Store a frame compressed, so a minute of video fits in memory."""
        if pixels.shape[2] == 4:
            ok, data = cv2.imencode(".png", pixels, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        else:
            ok, data = cv2.imencode(".jpg", pixels, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if ok:
            self.frames.append(data)
            self.times.append(start)

    def pixels(self, i):
        if self._cache[0] != i:
            frame = self.frames[i]
            if frame.ndim != 3:
                frame = cv2.imdecode(frame, cv2.IMREAD_UNCHANGED)
            if self.box:
                y0, y1, x0, x1 = self.box
                frame = frame[y0:y1, x0:x1]
            self._cache = (i, frame)
        return self._cache[1]

    def index_at(self, seconds):
        if not self.moving:
            return 0
        i = bisect_right(self.times, seconds % self.duration) - 1
        return self.hold[max(0, i)]

    def finish(self, skip=()):
        """Work out one fixed contrast range (per background) for the whole clip."""
        if not self.hold:
            self.hold = list(range(len(self.frames)))
        usable = [i for i in range(len(self.frames)) if i not in skip] or [0]
        counts = np.zeros((2, 256))
        for i in usable[::max(1, len(usable) // 40)]:
            frame = self.pixels(i)
            color = np.ascontiguousarray(frame[:, :, :3])
            for k, view in enumerate((color, 255 - color)):
                level = strength(view)
                if frame.shape[2] == 4:
                    level = level[frame[:, :, 3] > 127]
                counts[k] += np.bincount(level.ravel(), minlength=256)
        if counts.sum():
            share = np.cumsum(counts, axis=1) / counts.sum(axis=1, keepdims=True)
            self.on_black, self.on_white = [
                (int(np.searchsorted(row, 0.02)), int(min(255, np.searchsorted(row, 0.98))))
                for row in share]
        return self


def too_long(name, seconds=None):
    limit = "1 minute" if MAX_SECONDS == 60 else f"{MAX_SECONDS} seconds"
    length = f"is {clock_text(seconds)} long" if seconds else f"is longer than {limit}"
    return FriendlyError(
        f"{name} {length}",
        f"The limit is {limit}. Trim it to a shorter clip, then open it again.")


def damaged(name):
    return FriendlyError(
        f"{name} can't be read",
        "The file may be damaged or only partly copied. Check that it opens in "
        "another app such as Photos or VLC, then copy or download it again.")


def load_media(path, report, cancelled):
    """Turn a file into a Clip, or raise FriendlyError."""
    name = shorten(os.path.basename(path.rstrip("\\/")) or path)
    ext = os.path.splitext(path)[1].lower().lstrip(".")

    if os.path.isdir(path):
        raise FriendlyError(f"{name} is a folder",
                            "Open the folder and drop one image or video from it.")
    if not os.path.exists(path):
        raise FriendlyError(f"{name} can't be found",
                            "It may have been moved, renamed or deleted. Choose it again.")
    try:
        with open(path, "rb") as file:
            empty = not file.read(1)
    except OSError:
        raise FriendlyError(
            f"{name} can't be opened",
            "Another app may be using it, or you may not have permission. Close "
            "other apps that use it, or copy it to your Desktop and try that copy.")
    if empty:
        raise FriendlyError(f"{name} is empty",
                            "The file has no data in it. Copy or download it again.")

    # Images are recognized by their contents, so a wrong extension is fine.
    try:
        image = Image.open(path)
    except UnidentifiedImageError:
        image = None
    except (OSError, SyntaxError, ValueError):
        raise damaged(name)
    if image is not None and image.format != "MPEG":
        with image:
            try:
                return load_image(image, name, report, cancelled)
            except (OSError, SyntaxError, ValueError, EOFError):
                raise damaged(name)

    if ext in ("heic", "heif"):
        raise FriendlyError(
            "HEIC photos aren't supported",
            "Open the photo in your phone or the Photos app, save a copy as JPG, "
            "then open that copy.")
    if ext in VIDEO_TYPES or ext in IMAGE_TYPES or not ext:
        clip = load_video(path, name, report, cancelled)
        if clip:
            return clip
        if ext:
            raise damaged(name)
    raise FriendlyError(f"{name} isn't an image or video", SUPPORTED)


def to_pixels(image, longest):
    """Convert any Pillow image to a BGR array, or BGRA if it is see-through."""
    if image.mode.startswith(("I", "F")):            # 16-bit and scientific images
        data = np.nan_to_num(np.asarray(image, np.float32))
        data = (data - data.min()) * (255 / max(float(np.ptp(data)), 1e-6))
        image = Image.fromarray(data.astype(np.uint8))
    see_through = image.mode in ("RGBA", "LA", "PA", "La", "RGBa") or "transparency" in image.info
    pixels = np.asarray(image.convert("RGBA" if see_through else "RGB"))
    h, w = pixels.shape[:2]
    size = fit_size(w, h, longest)
    if size != (w, h):
        pixels = cv2.resize(pixels, size, interpolation=cv2.INTER_AREA)
    if see_through and pixels[:, :, 3].min() == 255:
        pixels, see_through = pixels[:, :, :3], False
    code = cv2.COLOR_RGBA2BGRA if see_through else cv2.COLOR_RGB2BGR
    return cv2.cvtColor(np.ascontiguousarray(pixels), code)


def load_image(image, name, report, cancelled):
    clip = Clip(name)
    count = getattr(image, "n_frames", 1)

    # Phone photos can hold several pictures too, so only trust animated formats.
    if count > 1 and image.format in ANIMATED_FORMATS:
        start = 0.0
        for i in range(count):
            if cancelled():
                raise Cancelled
            image.seek(i)
            length = image.info.get("duration") or 0
            clip.add(to_pixels(image, STORE_SIZE), start)
            start += (length if length > 10 else 100) / 1000     # as browsers do
            if start > MAX_SECONDS + 1:
                raise too_long(name)
            report((i + 1) / count)
        clip.duration = start
    else:
        image.draft("RGB", (IMAGE_SIZE, IMAGE_SIZE))     # opens huge JPGs quickly
        clip.frames = [to_pixels(ImageOps.exif_transpose(image), IMAGE_SIZE)]
    return clip.finish()


def load_video(path, name, report, cancelled):
    for backend in (cv2.CAP_FFMPEG, cv2.CAP_MSMF):
        video = cv2.VideoCapture(path, backend)
        if video.isOpened():
            break
    else:
        return None

    try:
        fps = video.get(cv2.CAP_PROP_FPS)
        fps = fps if 1 <= fps <= 1000 else 30.0
        expected = video.get(cv2.CAP_PROP_FRAME_COUNT) / fps
        expected = expected if 0 < expected < 1e6 else 0
        if expected > MAX_SECONDS + 1:
            raise too_long(name, expected)

        clip = Clip(name)
        bright, box = [], None
        now, last_kept, n = 0.0, -1.0, 0
        while video.grab():
            if cancelled():
                raise Cancelled
            # Phone videos vary their frame rate, so trust the timestamps.
            stamp = video.get(cv2.CAP_PROP_POS_MSEC) / 1000
            now = stamp if n == 0 or stamp > now else now + 1 / fps
            n += 1
            if now > MAX_SECONDS + 1:
                raise too_long(name)
            if last_kept >= 0 and now - last_kept < 1 / MAX_FPS - 0.004:
                continue
            ok, frame = video.retrieve()
            if not ok or frame is None:
                continue
            last_kept = now
            h, w = frame.shape[:2]
            size = fit_size(w, h, STORE_SIZE)
            if size != (w, h):
                frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            bright.append(float(gray.mean()))
            if len(bright) % 10 == 1:
                box = grow_box(box, gray)
            clip.add(frame, now)
            if expected:
                report(min(1.0, now / expected))
    finally:
        video.release()

    if not clip.frames:
        return None
    first = clip.times[0]
    clip.times = [t - first for t in clip.times]
    clip.duration = now - first + 1 / fps
    clip.box = box

    # Hold the last good frame during black flashes of up to a second.
    dark = np.array(bright) < np.median(bright) * 0.4
    clip.hold = list(range(len(dark)))
    if HIDE_BLACKOUTS:
        i = 0
        while i < len(dark):
            j = i
            while j < len(dark) and dark[j]:
                j += 1
            if 0 < i < j and clip.times[j - 1] - clip.times[i] <= 1.0:
                clip.hold[i:j] = [i - 1] * (j - i)
            i = max(j, i + 1)

    if expected and clip.duration < expected * 0.85:
        clip.notice = (f"Only {clip.duration:.1f} of {expected:.1f} seconds could be "
                       "read. The file may be partly copied.")
    return clip.finish(skip=set(np.flatnonzero(dark).tolist()))


def grow_box(box, gray):
    """Grow the crop to cover everything that isn't a black bar."""
    lit = gray > 16
    ys = np.flatnonzero(lit.mean(axis=1) > 0.01)
    xs = np.flatnonzero(lit.mean(axis=0) > 0.01)
    if not len(ys) or not len(xs):
        return box
    new = (int(ys[0]), int(ys[-1]) + 1, int(xs[0]), int(xs[-1]) + 1)
    if box is None:
        return new
    return (min(box[0], new[0]), max(box[1], new[1]),
            min(box[2], new[2]), max(box[3], new[3]))


class Loader(threading.Thread):
    """Loads a file in the background so the window never freezes."""

    def __init__(self, path):
        super().__init__(daemon=True)
        self.path = path
        self.name_shown = shorten(os.path.basename(path.rstrip("\\/")) or path)
        self.progress = 0.0
        self.clip = None
        self.error = None
        self.stop = False
        self.start()

    def report(self, progress):
        self.progress = progress

    def run(self):
        try:
            self.clip = load_media(self.path, self.report, lambda: self.stop)
        except FriendlyError as error:
            self.error = error
        except Cancelled:
            pass
        except MemoryError:
            self.error = FriendlyError(
                f"{self.name_shown} is too big for this computer's memory",
                "Close some other apps, or save a smaller copy and open that.")
        except Exception:
            traceback.print_exc()
            self.error = FriendlyError(
                f"{self.name_shown} couldn't be opened",
                "Something unexpected went wrong. The technical details are in the "
                "terminal window.")


# ======================================================================
# Drawing with characters
# ======================================================================

class Painter:
    """Draws pixels as colored characters, a whole frame at a time."""

    def __init__(self):
        self.glyph_cache = {}
        self.appear_cache = (None, None)

    def glyphs(self, cw):
        """Every character in RAMP as a grid of brightness, cw x 2cw pixels."""
        if cw not in self.glyph_cache:
            size = max(4, int(cw * 2.2))
            font = pygame.font.SysFont(MONO_FONTS, size, bold=True)
            while size > 4 and font.size("M")[0] > cw:
                size -= 1
                font = pygame.font.SysFont(MONO_FONTS, size, bold=True)
            sheet = np.zeros((len(RAMP), cw * 2, cw), np.uint8)
            for i, character in enumerate(RAMP):
                cell = pygame.Surface((cw, cw * 2))
                glyph = font.render(character, True, (255, 255, 255))
                cell.blit(glyph, glyph.get_rect(center=(cw // 2, cw)))
                sheet[i] = pygame.surfarray.array3d(cell)[:, :, 0].T
            # Fonts differ, so sort by how much ink each character really has.
            ink = sheet.reshape(len(RAMP), -1).sum(axis=1)
            self.glyph_cache[cw] = sheet[np.argsort(ink, kind="stable")]
        return self.glyph_cache[cw]

    @staticmethod
    def grid(area, aspect, detail):
        """Characters needed to fill the area: (columns, rows, cell width)."""
        width = max(1.0, min(area[0], area[1] * aspect))
        cw = max(MIN_CELL, round(width / detail))
        cols = max(1, int(width // cw))
        rows = max(1, min(int(area[1] // (cw * 2)), round(cols / aspect / 2)))
        return cols, rows, cw

    def appear(self, cols, rows):
        """Every cell gets a random moment when it shows up."""
        if self.appear_cache[0] != (cols, rows):
            moments = np.random.default_rng(7).random((rows, cols))
            self.appear_cache = ((cols, rows), moments)
        return self.appear_cache[1]

    def paint(self, pixels, contrast, grid, light, plain, reveal=1.0):
        cols, rows, cw = grid
        if pixels.shape[2] == 4:                  # see-through parts show background
            alpha = pixels[:, :, 3:].astype(np.uint16)
            back = 255 if light else 0
            mixed = (pixels[:, :, :3] * alpha + back * (255 - alpha)) // 255
            pixels = mixed.astype(np.uint8)
        shrink = pixels.shape[1] > cols or pixels.shape[0] > rows
        small = cv2.resize(pixels, (cols, rows),
                           interpolation=cv2.INTER_AREA if shrink else cv2.INTER_LINEAR)

        # On white, draw the negative on black and flip it at the end.
        if light:
            small = 255 - small
        lo, hi = contrast
        if not plain:                             # keep every visible color
            lo = min(lo, 32)
        if hi - lo < 64:                          # nearly flat pictures
            lo = max(0, hi - 64)
            hi = lo + 64

        level = (strength(small).astype(np.float32) - lo) / (hi - lo)
        level = np.clip(level, 0, 1) ** FAINT_BOOST * (len(RAMP) - 1)
        level = (level + 0.5).astype(np.uint8)
        if reveal < 1:
            level[self.appear(cols, rows) > reveal] = 0

        if plain:
            ink = PLAIN_ON_WHITE if light else PLAIN_ON_BLACK
            ink = [255 - c if light else c for c in reversed(ink)]
            ink = np.full((rows, cols, 3), ink, np.uint8)
        else:                                     # same hue, but brighter
            peak = np.maximum(small.max(axis=2, keepdims=True), 1).astype(np.float32)
            ink = (small * (255 / peak) ** VIVID).astype(np.uint8)

        size = (cols * cw, rows * cw * 2)
        shape = self.glyphs(cw)[level].transpose(0, 2, 1, 3).reshape(size[1], size[0])
        ink = cv2.resize(ink, size, interpolation=cv2.INTER_NEAREST)
        out = cv2.multiply(ink, cv2.merge([shape] * 3), scale=1 / 255)
        if light:
            out = cv2.bitwise_not(out)
        return pygame.image.frombuffer(out.tobytes(), size, "BGR")


def draw_eyes(look_x, look_y):
    """The welcome screen's eyes. look_x and look_y go from -1 to 1."""
    h, w = 150, 560
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    out = np.zeros((h, w, 3), np.float32)
    alpha = np.zeros((h, w), np.float32)
    for middle in (140, 420):
        dx, dy = x - middle, y - 75
        # An almond: where two big circles overlap.
        inside = np.minimum(172 - np.hypot(dx, dy - 108), 172 - np.hypot(dx, dy + 108))
        eye = np.clip(inside / 3, 0, 1)
        shade = 205 - 60 * np.clip(1 - inside / 26, 0, 1)
        color = np.dstack([shade, shade * 0.97, shade * 0.95])
        ix, iy = dx - look_x * 46, dy - look_y * 20
        r = np.hypot(ix, iy)
        streaks = 0.82 + 0.18 * np.sin(np.arctan2(iy, ix) * 14)
        iris = np.dstack([90 + r * 1.2, 120 + r * 2.0, 40 + r * 1.0]) * streaks[..., None]
        color = np.where((r < 46)[..., None], iris, color)
        color = np.where((r < 19)[..., None], 12, color)
        glint = np.hypot(ix + 15, iy + 15) < 8
        color = np.where(glint[..., None], 255, color)
        lid = np.clip(1 - np.abs(inside) / 5, 0, 1)[..., None]
        color = color * (1 - lid) + np.array([120, 120, 125]) * lid
        out = np.where((eye > 0)[..., None], color, out)
        alpha = np.maximum(alpha, eye)
    return np.dstack([out, alpha * 255]).clip(0, 255).astype(np.uint8)


# ======================================================================
# The window
# ======================================================================

MONO_FONTS = "consolas,menlo,dejavusansmono,couriernew"
UI_FONTS = "segoeui,helveticaneue,notosans,dejavusans,arial"

# The file picker runs as its own small program, so it can't freeze the window.
PICKER = """
import sys, tkinter
from tkinter import filedialog
root = tkinter.Tk()
root.withdraw()
root.attributes("-topmost", True)
images, videos = sys.argv[1].split(), sys.argv[2].split()
def spread(types):
    return [p for t in types for p in ("*." + t, "*." + t.upper())]
path = filedialog.askopenfilename(parent=root, title="Choose an image or video", filetypes=[
    ("Images and videos", spread(images + videos)), ("Images", spread(images)),
    ("Videos", spread(videos)), ("All files", "*")])
sys.stdout.buffer.write((path or "").encode("utf-8"))
"""


class App:
    def __init__(self):
        pygame.display.init()
        pygame.font.init()
        pygame.display.set_caption("ASCII Art")
        desk_w, desk_h = pygame.display.get_desktop_sizes()[0]
        self.scale = min(2.5, max(1.0, desk_h / 1080))
        self.window_size = (min(int(1100 * self.scale), int(desk_w * 0.9)),
                            min(int(740 * self.scale), int(desk_h * 0.85)))
        self.fullscreen = False
        self.screen = pygame.display.set_mode(self.window_size, pygame.RESIZABLE)
        pygame.key.set_repeat(400, 60)

        self.font = pygame.font.SysFont(UI_FONTS, self.px(18))
        self.big = pygame.font.SysFont(UI_FONTS, self.px(30))
        self.painter = Painter()
        self.clock = pygame.time.Clock()

        self.clip = None
        self.loader = None
        self.error = None
        self.notice = ("", 0)
        self.picker = None
        self.back_to_full = False
        self.dropped = 0

        self.light = LIGHT_BACKGROUND
        self.plain = False
        self.detail = DETAIL
        self.started = time.monotonic()
        self.mouse_moved = time.monotonic()
        self.buttons = []            # (rectangle, action), rebuilt every redraw
        self.art = (None, None)      # (what it shows, finished picture)
        self.running = True

    # ---------- small helpers ----------

    def px(self, size):
        return round(size * self.scale)

    @property
    def paper(self):
        return (255, 255, 255) if self.light else (0, 0, 0)

    def tone(self, strength):
        """A gray that stands out from the background by `strength` (0 to 1)."""
        value = round(255 * strength)
        value = 255 - value if self.light else value
        return value, value, value

    def say(self, text, seconds=5.0):
        self.notice = (text, time.monotonic() + seconds)

    # ---------- actions ----------

    def open(self, path):
        if self.loader:
            self.loader.stop = True
        self.error = None
        self.loader = Loader(path)

    def choose_file(self):
        if self.picker:
            return
        if self.fullscreen:              # keep the picker from hiding behind us
            self.toggle_fullscreen()
            self.back_to_full = True
        hide = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            self.picker = subprocess.Popen(
                [sys.executable, "-c", PICKER, " ".join(IMAGE_TYPES), " ".join(VIDEO_TYPES)],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, creationflags=hide)
        except OSError:
            self.picker_failed()

    def picker_failed(self):
        self.error = FriendlyError(
            "The file picker can't open on this computer",
            "Drag a file from its folder and drop it on this window instead.")

    def check_picker(self):
        if not self.picker or self.picker.poll() is None:
            return
        path = self.picker.stdout.read().decode("utf-8", "replace").strip("\r\n")
        failed = self.picker.returncode != 0
        self.picker.stdout.close()
        self.picker = None
        if self.back_to_full:
            self.back_to_full = False
            self.toggle_fullscreen()
        if failed:
            self.picker_failed()
        elif path:
            self.open(path)

    def check_loader(self):
        loader = self.loader
        if not loader or loader.is_alive():
            return
        self.loader = None
        if loader.error:
            self.error = loader.error
        elif loader.clip:
            self.clip = loader.clip
            pygame.display.set_caption(f"{self.clip.name} - ASCII Art")
            self.replay()
            if self.clip.notice:
                self.say(self.clip.notice, 9)
            elif self.clip.on_black[1] < 24 and not self.light:
                self.say("This is almost all black. Try the white background.", 7)
            elif self.clip.on_white[1] < 24 and self.light:
                self.say("This is almost all white. Try the black background.", 7)

    def replay(self):
        self.started = time.monotonic()
        self.art = (None, None)

    def set_light(self, light):
        self.light = light

    def set_plain(self, plain):
        self.plain = plain

    def change_detail(self, step):
        """Move to the next detail level that really looks different."""
        if not self.clip:
            return
        now = self.clip_grid()
        steps = DETAIL_STEPS if step > 0 else DETAIL_STEPS[::-1]
        for detail in steps:
            if (detail - self.detail) * step > 0 and self.clip_grid(detail) != now:
                self.detail = detail
                return
        self.say("That's the most detail this window can show. Make it bigger for more."
                 if step > 0 else "That's the least detail.", 3)

    def toggle_fullscreen(self):
        self.fullscreen = not self.fullscreen
        if self.fullscreen:
            self.window_size = self.screen.get_size()
            sizes = pygame.display.get_desktop_sizes()
            self.screen = pygame.display.set_mode(sizes[0], pygame.FULLSCREEN)
            self.say("Press Esc to leave full screen", 3)
        else:
            self.screen = pygame.display.set_mode(self.window_size, pygame.RESIZABLE)
            pygame.mouse.set_visible(True)

    def escape(self):
        if self.error:
            self.error = None
        elif self.loader:
            self.loader.stop = True
        elif self.fullscreen:
            self.toggle_fullscreen()
        else:
            self.running = False

    # ---------- input ----------

    def handle(self, event):
        if event.type == pygame.QUIT:
            self.running = False
        elif event.type == pygame.DROPBEGIN:
            self.dropped = 0
        elif event.type == pygame.DROPFILE:
            self.dropped += 1
            if self.dropped == 1:
                self.open(event.file)
            else:
                self.say("One at a time: only the first file was opened.")
        elif event.type == pygame.DROPCOMPLETE:
            self.dropped = 0
        elif event.type == pygame.DROPTEXT:
            self.error = FriendlyError(
                "That's a link or text, not a file",
                "Save the picture or video to your computer first, then drop the file here.")
        elif event.type == pygame.MOUSEMOTION:
            self.mouse_moved = time.monotonic()
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            self.mouse_moved = time.monotonic()
            for rect, action in reversed(self.buttons):
                if rect.collidepoint(event.pos):
                    action()
                    break
        elif event.type == pygame.KEYDOWN:
            self.key(event)

    def key(self, event):
        if event.key == pygame.K_ESCAPE:
            self.escape()
        elif event.key in (pygame.K_F11, pygame.K_f):
            self.toggle_fullscreen()
        elif event.key == pygame.K_o or (self.error and event.key == pygame.K_RETURN):
            self.choose_file()
        elif not self.clip and event.key in (pygame.K_RETURN, pygame.K_SPACE):
            self.choose_file()
        elif event.key == pygame.K_b:
            self.set_light(not self.light)
        elif event.key == pygame.K_c:
            self.set_plain(not self.plain)
        elif event.key == pygame.K_r:
            self.replay()
        elif event.unicode in ("+", "="):
            self.change_detail(1)
        elif event.unicode in ("-", "_"):
            self.change_detail(-1)

    # ---------- drawing ----------

    def text(self, words, center, font=None, strength=0.92):
        image = (font or self.font).render(words, True, self.tone(strength))
        self.screen.blit(image, image.get_rect(center=center))

    def wrap(self, words, width, font=None):
        font = font or self.font
        lines = [""]
        for word in words.split():
            longer = f"{lines[-1]} {word}".strip()
            if lines[-1] and font.size(longer)[0] > width:
                lines.append(word)
            else:
                lines[-1] = longer
        return lines

    def button(self, label, rect, action, on=False, strong=False):
        hover = rect.collidepoint(pygame.mouse.get_pos()) and pygame.mouse.get_focused()
        if strong or on:
            fill, ink = (0.80 if hover and strong else 0.92), 0.0
        else:
            fill, ink = (0.30 if hover else 0.17), 0.92
        pygame.draw.rect(self.screen, self.tone(fill), rect, border_radius=self.px(5))
        self.text(label, rect.center, strength=ink)
        self.buttons.append((rect, action))

    def button_size(self, label):
        return self.font.size(label)[0] + self.px(26), self.px(36)

    def clip_grid(self, detail=None):
        """How many characters the current clip gets in the current window."""
        w, h = self.screen.get_size()
        if not self.fullscreen:
            h -= self.toolbar_height()
        pixels = self.clip.pixels(0)
        aspect = pixels.shape[1] / pixels.shape[0]
        return self.painter.grid((w, max(1, h)), aspect, detail or self.detail)

    def draw_clip(self):
        grid = self.clip_grid()
        t = time.monotonic() - self.started
        reveal = min(1.0, t / INTRO) if INTRO > 0 else 1.0
        shown = round(reveal * 150)              # 150 steps look smooth enough
        frame = self.clip.index_at(t)
        want = (self.clip, frame, grid, self.light, self.plain, shown)
        if self.art[0] != want:
            picture = self.painter.paint(
                self.clip.pixels(frame),
                self.clip.on_white if self.light else self.clip.on_black,
                grid, self.light, self.plain, reveal)
            self.art = (want, picture)
        w, h = self.screen.get_size()
        if not self.fullscreen:
            h -= self.toolbar_height()
        self.screen.blit(self.art[1], self.art[1].get_rect(center=(w // 2, h // 2)))

    def draw_welcome(self):
        w, h = self.screen.get_size()
        label = "Choose a file"
        bw, bh = self.button_size(label)
        hints = self.wrap("Any size. JPG, PNG, GIF, WebP, MP4, MKV, MOV and more. "
                          "Videos and GIFs can be up to 1 minute long.", min(w * 0.9, self.px(560)))
        line = self.font.get_linesize()
        words_height = self.px(48) + self.px(20) + bh + self.px(24) + line * len(hints)

        # The eyes take the space that's left, and follow the mouse.
        room = h - words_height - self.px(70)
        eyes_h = min(room, self.px(230), w * 0.8 * 150 / 560)
        top = (h - words_height - max(0, eyes_h) - self.px(24)) // 2
        if eyes_h > self.px(50):
            middle = (w / 2, top + eyes_h / 2)
            mx, my = pygame.mouse.get_pos()
            if not pygame.mouse.get_focused():
                mx, my = w / 2, h * 0.8
            dx, dy = (mx - middle[0]) / (w / 2), (my - middle[1]) / (h / 2)
            far = max(1.0, math.hypot(dx, dy))
            look = round(dx / far, 2), round(dy / far, 2)
            grid = self.painter.grid((eyes_h * 560 / 150, eyes_h), 560 / 150, 100)
            reveal = min(1.0, (time.monotonic() - self.started) / 1.5)
            want = ("eyes", look, grid, self.light, reveal)
            if self.art[0] != want:
                self.art = (want, self.painter.paint(
                    draw_eyes(*look), (0, 235), grid, self.light, False, reveal))
            self.screen.blit(self.art[1], self.art[1].get_rect(center=middle))
            top += eyes_h + self.px(24)

        y = top + self.px(24)
        title = self.big
        if title.size("Drop an image or video here")[0] > w * 0.94:
            title = self.font
        self.text("Drop an image or video here", (w // 2, y), title)
        y += self.px(24) + self.px(20)
        self.button(label, pygame.Rect((w - bw) // 2, y, bw, bh), self.choose_file, strong=True)
        y += bh + self.px(24) + line // 2
        for hint in hints:
            self.text(hint, (w // 2, y), strength=0.62)
            y += line

    def toolbar_rows(self):
        """Toolbar items, wrapped onto more rows when the window is narrow."""
        groups = [
            [("Open file", self.choose_file, False)],
            [("Draw again", self.replay, False)],
            ["Background", ("Black", lambda: self.set_light(False), not self.light),
             ("White", lambda: self.set_light(True), self.light)],
            ["Color", ("Picture", lambda: self.set_plain(False), not self.plain),
             ("Plain", lambda: self.set_plain(True), self.plain)],
            ["Detail", ("−", lambda: self.change_detail(-1), False),
             ("+", lambda: self.change_detail(1), False)],
            [("Exit full screen" if self.fullscreen else "Full screen",
              self.toggle_fullscreen, False)],
        ]
        gap, tight = self.px(22), self.px(3)
        rows, used = [[]], 0
        for group in groups:
            width = -tight
            for item in group:
                if isinstance(item, str):
                    width += self.font.size(item)[0] + self.px(10)
                else:
                    width += self.button_size(item[0])[0] + tight
            if rows[-1] and used + gap + width > self.screen.get_width() - self.px(24):
                rows.append([])
                used = 0
            used += width + (gap if rows[-1] else 0)
            rows[-1].append((group, width))
        return rows

    def toolbar_height(self):
        return len(self.toolbar_rows()) * self.px(44) + self.px(12)

    def draw_toolbar(self):
        w, h = self.screen.get_size()
        rows = self.toolbar_rows()
        height = self.toolbar_height()
        pygame.draw.rect(self.screen, self.tone(0.09), (0, h - height, w, height))
        gap, tight = self.px(22), self.px(3)
        y = h - height + self.px(10)
        for row in rows:
            x = (w - sum(width for _, width in row) - gap * (len(row) - 1)) // 2
            for group, _ in row:
                for item in group:
                    if isinstance(item, str):
                        image = self.font.render(item, True, self.tone(0.68))
                        self.screen.blit(image, (x, y + (self.px(36) - image.get_height()) // 2))
                        x += image.get_width() + self.px(10)
                    else:
                        label, action, on = item
                        bw, bh = self.button_size(label)
                        self.button(label, pygame.Rect(x, y, bw, bh), action, on)
                        x += bw + tight
                x += gap - tight
            y += self.px(44)

    def draw_panel(self, title, body, buttons, progress=None):
        """A message in the middle of the window. It covers the other buttons."""
        self.buttons = []
        w, h = self.screen.get_size()
        width = min(w - self.px(24), self.px(560))
        inner = width - self.px(56)
        titles = self.wrap(title, inner, self.big)
        lines = self.wrap(body, inner) if body else []
        big, line = self.big.get_linesize(), self.font.get_linesize()
        height = self.px(28) * 2 + big * len(titles) + self.px(36)
        height += self.px(12) + line * len(lines) if lines else 0
        height += self.px(30) if progress is not None else 0
        height += self.px(24)
        box = pygame.Rect((w - width) // 2, max(0, (h - height) // 2), width, height)

        veil = pygame.Surface((w, h))
        veil.fill(self.paper)
        veil.set_alpha(150)
        self.screen.blit(veil, (0, 0))
        pygame.draw.rect(self.screen, self.tone(0.13), box, border_radius=self.px(8))
        pygame.draw.rect(self.screen, self.tone(0.36), box, max(1, self.px(1)),
                         border_radius=self.px(8))
        x, y = box.x + self.px(28), box.y + self.px(28)
        for words in titles:
            self.screen.blit(self.big.render(words, True, self.tone(0.96)), (x, y))
            y += big
        y += self.px(12) if lines else 0
        for words in lines:
            self.screen.blit(self.font.render(words, True, self.tone(0.78)), (x, y))
            y += line
        if progress is not None:
            y += self.px(18)
            bar = pygame.Rect(x, y, inner, self.px(8))
            pygame.draw.rect(self.screen, self.tone(0.28), bar, border_radius=self.px(4))
            bar.width = max(self.px(8), round(inner * progress))
            pygame.draw.rect(self.screen, self.tone(0.92), bar, border_radius=self.px(4))
            y += self.px(12)
        y += self.px(24)
        for label, action, strong in buttons:
            bw, bh = self.button_size(label)
            self.button(label, pygame.Rect(x, y, bw, bh), action, strong=strong)
            x += bw + self.px(8)

    def draw_notice(self):
        words, until = self.notice
        if time.monotonic() > until:
            return
        w = self.screen.get_width()
        lines = self.wrap(words, w - self.px(60))
        line = self.font.get_linesize()
        width = max(self.font.size(words)[0] for words in lines) + self.px(32)
        box = pygame.Rect((w - width) // 2, self.px(16), width, line * len(lines) + self.px(16))
        pygame.draw.rect(self.screen, self.tone(0.92), box, border_radius=self.px(5))
        for i, words in enumerate(lines):
            self.text(words, (w // 2, box.y + self.px(8) + line * i + line // 2), strength=0.0)

    def draw(self):
        self.buttons = []
        self.screen.fill(self.paper)
        # In full screen, the controls hide until the mouse moves.
        controls = not self.fullscreen or time.monotonic() - self.mouse_moved < 2.5
        if self.clip:
            self.draw_clip()
            if controls:
                self.draw_toolbar()
        else:
            self.draw_welcome()
        if self.fullscreen:
            pygame.mouse.set_visible(controls or bool(self.error or self.loader))
        if self.loader:
            self.draw_panel(f"Opening {self.loader.name_shown}", "",
                            [("Cancel", self.escape, False)], self.loader.progress)
        elif self.error:
            self.draw_panel(self.error.title, self.error.advice, [
                ("Choose another file", self.choose_file, True),
                ("Close", self.escape, False)])
        self.draw_notice()
        pygame.display.flip()

    # ---------- main loop ----------

    def needs_redraw(self):
        now = time.monotonic()
        if self.loader or now - 0.2 < self.notice[1] or now - self.started < INTRO + 0.2:
            return True
        if self.fullscreen and now - self.mouse_moved < 3:
            return True
        if not self.clip or not self.clip.moving:
            return False
        return self.art[0] is None or self.art[0][1] != self.clip.index_at(now - self.started)

    def run(self):
        redraw = True
        while self.running:
            events = pygame.event.get()
            for event in events:
                self.handle(event)
            self.check_picker()
            was_loading = self.loader
            self.check_loader()
            if self.running and (redraw or events or was_loading or self.needs_redraw()):
                self.draw()
            redraw = self.needs_redraw()
            self.clock.tick(60)
        if self.loader:
            self.loader.stop = True
        if self.picker:
            self.picker.kill()


def main():
    try:
        app = App()
    except pygame.error as error:
        print(f"\nASCII couldn't open a window: {error}")
        print("Check that you're running it on a computer with a screen.")
        sys.exit(1)
    if len(sys.argv) > 1:
        app.open(sys.argv[1])
    try:
        app.run()
    except KeyboardInterrupt:
        pass
    finally:
        pygame.quit()


if __name__ == "__main__":
    main()