# ASCII Art

Turns any image, GIF or short video into live ASCII art, drawn in the picture's own colors. Drop a file on the window and the characters draw in like a reveal. Videos and GIFs then play frame by frame.

## Project structure

```
ascii-eyes/
├── ascii_art.py
├── README.md
└── requirements.txt
```

## Setup

```
pip install -r requirements.txt
```

## Run

```
python ascii_art.py
```

Then drop a file on the window, or click **Choose a file**.

To open a file straight away:

```
python ascii_art.py 1000105898.mp4
```

## What you can open

|        | Formats                                       | Limit    |
| ------ | --------------------------------------------- | -------- |
| Images | JPG, PNG, GIF, WebP, BMP, TIFF, AVIF and more | Any size |
| Videos | MP4, MKV, MOV, AVI, WebM, WMV and more        | 1 minute |

Animated GIFs also have the 1 minute limit. Videos play without sound. HEIC photos aren't supported, so save them as JPG first.

## Controls

| Button      | Key          | What it does                                 |
| ----------- | ------------ | -------------------------------------------- |
| Open file   | `O`          | Choose another image or video                |
| Draw again  | `R`          | Replay the draw-in effect                    |
| Background  | `B`          | Switch between black and white               |
| Color       | `C`          | The picture's own colors, or one plain color |
| Detail      | `+` / `-`    | More or fewer characters                     |
| Full screen | `F11` or `F` | Fill the whole screen                        |
|             | `Esc`        | Close a message, leave full screen, or quit  |

You can resize or maximize the window at any time, and the art refits itself. In full screen, the buttons hide until you move the mouse.

## Settings

Edit the block at the top of `ascii_art.py`:

| Setting                             | What it does                                                |
| ----------------------------------- | ----------------------------------------------------------- |
| `MAX_SECONDS`                       | Longest video or GIF allowed                                |
| `DETAIL`                            | ASCII characters across the picture at the start            |
| `INTRO`                             | Seconds for the draw-in effect                              |
| `RAMP`                              | Characters used                                             |
| `VIVID`                             | How much colors are brightened (0 = exact, 1 = brightest)   |
| `FAINT_BOOST`                       | Below 1, faint areas get stronger characters                |
| `LIGHT_BACKGROUND`                  | `True` to start with a white background                     |
| `PLAIN_ON_BLACK` / `PLAIN_ON_WHITE` | Character color when Color is set to Plain                  |
| `HIDE_BLACKOUTS`                    | Holds the last frame during black flashes of up to 1 second |

## How it works

1. Loads the file in the background. Videos are shrunk, limited to 30 frames per second, and black bars are cropped away.
2. Shrinks each frame to a grid with one cell per character.
3. Picks a character for each cell by how much it stands out from the background, and colors it with the picture's color at that spot.
4. Draws the grid with pygame, revealing each cell at a random moment during `INTRO`.

## If something goes wrong

The app explains most problems in its window. Two that it can't:

- **Dropping a file from a phone does nothing.** Copy the file to your computer first, then drop it.
- **`ModuleNotFoundError` or "a package is missing".** Run the setup command again with the same Python that runs the app, for example `py -3.15 -m pip install -r requirements.txt`.
