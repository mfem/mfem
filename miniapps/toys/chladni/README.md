# Chladni Miniapp: Sand Figures on a Vibrating Plate

When sand is sprinkled on a metal plate and the plate is made to vibrate, the
sand collects along the lines that do not move, the nodal lines, and draws a
figure. Ernst Chladni made these figures famous around 1800. This toy shows
them for a plate shaken at one point, and lets you hear the plate. The plate is
approximated by a membrane with a free edge, the classical model of Chladni's
square-plate figures. The sand is modelled by its density: it diffuses where
the plate shakes, so that it collects along the nodal lines, and it is slowly
re-sprinkled so that new figures can form. The re-sprinkling is a modelling
device, not physics. The option `-grains` only changes how this density is
drawn.

___

The displacement u of the plate satisfies

    u_tt + C u_t = c² Δu + s(t) g(x),   ∂u/∂n = 0 on the boundary,

where g is a small bump at the driver point, s(t) is the driving signal, the
damping C is stronger for higher modes, and the wave speed c is set so that the
lowest mode has the frequency `-pitch`. The lowest modes are computed first.
The equation is solved with linear elements, a lumped mass matrix and explicit
central differences, with a time step that is stable on any mesh. The sand
density ρ follows

    ρ_t = Δ(μ a ρ) + (1 - ρ)/T,

where a is large where the plate shakes (from the running average of u²) and
nearly zero near the nodal lines, and T = 2 s is the re-sprinkling time. The
displacement at the driver is the sound.

___

## Building

With MFEM built, run in this directory:

    make chladni

The script `chladni.sh` needs this build in this directory. With CMake the
executable is called `toy_chladni` and is in the build directory: use the
commands written out below instead of the script.

## Running

    ./chladni
    ./chladni -freq 400
    ./chladni -freq 150 -sweep 300 -t 10
    ./chladni -freq 150 -sweep 600 -t 20
    ./chladni -x '0 0'
    ./chladni -m ../../../data/disc-nurbs.mesh -r 4
    ./chladni -m ../../../data/disc-nurbs.mesh -r 4 -freq 379.8
    ./chladni -m ../../../data/disc-nurbs.mesh -r 4 -freq 150 -sweep 400 -t 6
    ./chladni -freq 400 -grains 30000

These need a running GLVis server, whose window shows the sand with the
frequency at which the plate is being shaken (also in the video frames). The
first five use the square plate, the next three a circular one, and the last
one draws the sand as grains. By default the plate steps through the
resonances that the driver excites, holding each one for 1.2 seconds so that
its figure forms. With `-freq` it is shaken at one frequency, and with
`-sweep` the frequency glides from `-freq` to `-sweep`, and back again in
alternate passes when looping with `-play-sound`. `-x` moves the driver
(relative to the bounding box, `'0 0'` is a corner; the default is the
center), and `-m` and `-r` choose another plate.

The toy prints the mode frequencies of the plate, nearly equal ones once.
Frequencies close to one of them give the clearest figures. Those in
parentheses are barely excited by the driver, because it sits on or near their
nodal lines, and are skipped when stepping through the resonances.

## Playing the sound in real time

You need `ffmpeg` on macOS (e.g. `brew install ffmpeg`), or `aplay` (from
alsa-utils) on Linux. This does not work on Windows, where the standard output
is not binary.

With `-play-sound` the toy runs in real time and writes its sound as raw
16-bit mono PCM at 44100 Hz to the standard output, so it must be piped into a
player. It loops until stopped with Ctrl-C or by closing the GLVis window; add
`-no-loop` for a single pass. All messages go to the standard error.

The script `chladni.sh` in this directory does the piping; it runs `./chladni`
here, so relative mesh paths are relative to this directory:

    ./chladni.sh play
    ./chladni.sh play -freq 400
    ./chladni.sh play -freq 150 -sweep 300 -t 10
    ./chladni.sh play -freq 150 -sweep 600 -t 20
    ./chladni.sh play -x '0 0'
    ./chladni.sh play -m ../../../data/disc-nurbs.mesh -r 4
    ./chladni.sh play -m ../../../data/disc-nurbs.mesh -r 4 -freq 379.8
    ./chladni.sh play -m ../../../data/disc-nurbs.mesh -r 4 -freq 150 -sweep 400 -t 6
    ./chladni.sh play -grains 10000

The environment variable `CHLADNI_PLAYER` replaces its player command. Without
the script, define the player once in your shell (bash or zsh) on macOS,

    player() { ffmpeg -loglevel error -f s16le -ar 44100 -ac 1 -i - \
                      -f audiotoolbox -; }

or on Linux,

    player() { aplay -q -t raw -f S16_LE -r 44100 -c 1; }

and add `-play-sound | player` to any run, e.g.

    ./chladni -play-sound | player
    ./chladni -freq 150 -sweep 300 -t 10 -play-sound | player
    ./chladni -m ../../../data/disc-nurbs.mesh -r 4 -freq 379.8 -play-sound | player

All the runs above keep up with real time on a recent laptop, and so do the
square and the circle with `-r 4` and up to about 10000 grains. The square and
the circle with `-r 5`, and 30000 grains, fall behind: the toy then prints a
warning and the sound stutters. A slow GLVis, e.g. over a remote connection,
can also make the sound stutter; `-no-vis` plays the sound without pictures.

## Saving a video with the sound

With `-video` the toy runs once (no loop) as fast as it can, not paced to the
wall clock, writes the sound to the standard output, and makes GLVis save an
image of every frame, 25 per second of sound. GLVis must run on the same
machine; it saves the images output/chladni-0001.png, output/chladni-0002.png,
... (PNG if GLVis was built with PNG support) in the subdirectory output/ of
the directory where the toy runs, which must exist, and ffmpeg then joins them
with the sound. If the path of the toy's directory contains blanks, the images
go to the directory where the GLVis server was started instead. The script
creates output/ and does all the steps:

    ./chladni.sh video
    ./chladni.sh video -freq 150 -sweep 300 -t 10
    ./chladni.sh video -m ../../../data/disc-nurbs.mesh -r 4
    ./chladni.sh video -m ../../../data/disc-nurbs.mesh -r 5 -freq 150 -sweep 400
    ./chladni.sh video -grains 30000

Each writes output/chladni.mp4, next to the images and the sound
output/chladni.raw. The fourth one is too slow for real time but fine for a
video. The same steps by hand:

1. Start an on-screen GLVis server on this machine (in another terminal,
   e.g. `glvis` if it is in your path). In testing, GLVis's headless mode
   (`glvis -hl`) crashed when saving the images, so a GLVis with a window is
   needed.
2. Create output/ and remove old images there:
   `mkdir -p output; rm -f output/chladni-[0-9]*.png`
3. Run the toy with `-video`, sending the sound to a file:
   `./chladni -freq 150 -sweep 300 -t 10 -video > output/chladni.raw`
4. Wait until GLVis has saved the last image, a few seconds after the toy
   ends; here output/chladni-0250.png (10 seconds times 25 images per
   second).
5. Join the images and the sound (the padding makes the frame size even):

       ffmpeg -framerate 25 -i output/chladni-%04d.png -f s16le -ar 44100 \
              -ac 1 -i output/chladni.raw -vf "pad=ceil(iw/2)*2:ceil(ih/2)*2" \
              -pix_fmt yuv420p output/chladni.mp4

The video has 25 frames per second and the size of the GLVis window in pixels,
e.g. 1000x900 for the default 500x450 window on a display with 2x scaling.

`./chladni.sh play video ...` plays the sound in real time while recording;
by hand, `./chladni ... -play-sound -video | tee output/chladni.raw | player`
replaces step 3. The video is the same as without `play`, since the
simulation does not depend on the pacing. If GLVis cannot save 25 images a
second, the live sound may stutter while the saved video stays clean.

## Grains

`-grains N` draws the sand density as about N small grains instead of a smooth
field, e.g. `-grains 30000` (10000 or fewer with `-play-sound`). Each element
shows a number of grains that follows the sand on it, at fixed random places,
so the grains appear and disappear in place rather than travel. The simulation
and the sound do not depend on `-grains`. It needs a planar 2D mesh.

## Options

| Option | Default | Meaning |
|---|---|---|
| `-m` | `../../../data/inline-quad.mesh` | Mesh file |
| `-r` | 3 | Number of uniform refinements |
| `-pitch` | 100 | Frequency of the lowest mode in Hz |
| `-x` | `'0.5 0.5'` | Driver position relative to the bounding box |
| `-decay` | 0.5 | Decay time of the lowest mode in seconds |
| `-freq` | 0 (step through the resonances) | Shake the plate at this frequency in Hz |
| `-sweep` | 0 (off) | Glide from `-freq` to this frequency in Hz, and back again in alternate passes of a `-play-sound` loop |
| `-hold` | 1.2 | Without `-freq`: seconds on each resonance |
| `-t` | 4 for `-freq`, 10 for a sweep, otherwise once up the resonances | Run time in seconds; in a `-play-sound` loop only the time of one sweep pass |
| `-play-sound` | off | Write the sound to the standard output in real time |
| `-loop` / `-no-loop` | loop | With `-play-sound`, repeat until stopped |
| `-video` | off | Write the sound once (paced only with `-play-sound`) and make GLVis save the frames in output/ (which must exist) |
| `-grains` | 0 (smooth density) | Draw the sand as about this many grains (planar meshes) |
| `-vis` / `-no-vis` | on | GLVis visualization |

At the end the toy writes the mesh and the sand density to chladni.mesh and
chladni.gf in the directory where it runs; view them with
`glvis -m chladni.mesh -g chladni.gf`. The directory output/ holds only the
video files (images, sound and mp4).

## Known limits

- Higher figures need finer meshes (`-r`) and sharper resonances (larger
  `-decay`), and finer meshes are slower.
- The membrane is only an approximation of a real plate, whose figures (for a
  plate of uniform thickness) come from a fourth-order equation.
- Surface and 3D meshes run, but their figures are a curiosity; `-grains`
  needs a planar 2D mesh.
- The mesh must be connected and conforming (no hanging nodes).
- The modes are computed before the first sound, which takes a while on fine
  meshes, e.g. about 18 seconds for the square with `-r 5`.
- A video holds at most 9999 frames (400 seconds).
- Frequencies above half the sample rate (22050 Hz) alias in the sound.
