# Checking an ICEYE radar image against 13 mirrors in the desert

![The reflector field in the radar image](docs/images/field.png)

*ICEYE-X75, Rosamond dry lake, California, 25 April 2026. Circles mark the metal corner reflectors that
NASA's Jet Propulsion Laboratory (JPL) keeps there to calibrate radars. The five bright points without a
circle are larger reflectors that face the other way. © ICEYE, CC BY 4.0.*

How sharp is a radar image, how exactly does it place things, and can its brightness be trusted? A corner
reflector answers all three: its position is surveyed to a few centimetres and its echo can be calculated.
This project finds the reflectors in one open ICEYE image and compares each echo with theory.

The image was taken 26 days after the satellite was launched. That makes it a good example of what still
has to be adjusted in a new radar.

## Answer

| Question | Measured | Expected |
| --- | ---: | ---: |
| Sharpness across the track (slant range) | 0.634 m | 0.626 m |
| Sharpness along the track | 2.75 m | 2.66 m |
| First sidelobe, across / along | -12.7 / -14.4 dB | -13.3 dB |
| Position across the track | **37.08 m too far** | about 2.3 m, from the air |
| Position along the track | 2.19 m | 0 m |
| Spread between the 13 reflectors, across / along | **3 cm / 12 cm** | |

![Echo, position and brightness](docs/images/results.png)

- **Focus: good.** The echo of the best reflector follows the theoretical curve down to -40 dB.
- **Position: one constant is missing.** Everything lies 37 m too far from the radar, which is about 115 m
  on the map. But all 13 reflectors agree to within 3 cm, so the image is not distorted. Air slows the
  signal down and explains 2.3 m. The rest equals a time error of 232 nanoseconds. One number across
  the track and one along it (2.2 m) repair the whole image.
- **Brightness: not usable as delivered.** The calibration factor in the file is 3.10. The middle value of
  all 142 stripmap images in the open archive is 0.00000066, and only one other image is as far off
  ([`calibration_factors.csv`](results/calibration_factors.csv)). The reflectors give 0.00000097, only 1.7 dB
  above that middle value.
- **Know your reference.** The reflectors are far from equally bright. The two that JPL replaced with new ones in
  2022 return the most, so the constant is taken from them. The others return 3 to 23 dB less than the
  calculation says. I suspect panels that are not flat enough for a 3 cm wave, but cannot prove it: the two
  weakest, CR07 and CR10, were repaired as late as 2023. Averaging all 13 would have moved the constant by
  about 9 dB. Their positions are still fine.

Every reflector is in [`results/reflectors.csv`](results/reflectors.csv), the summary in
[`results/summary.json`](results/summary.json).

## How it works

1. **Survey:** JPL's table for the day of the image, moved with the ground (2.4 cm a year here)
   ([`reflectors.py`](src/sarquality/reflectors.py)). An older list that is also online puts some reflectors
   metres away from where they stand today.
2. **Prediction:** the orbit in the file gives the moment when each reflector is exactly beside the satellite,
   and its distance at that moment ([`geometry.py`](src/sarquality/geometry.py)).
3. **Measurement:** each echo is enlarged 16 times without loss, then its peak, width, sidelobes and energy
   are read off ([`point.py`](src/sarquality/point.py)).
4. **Comparison:** position against the survey, energy against the calculated cross-section for the angle at
   which the radar looks into the reflector ([`report.py`](src/sarquality/report.py)).

## Run it

Python 3.10 or newer, no account needed. Only the part with the reflectors is read, about 15 MB.

```
pip install -e ".[dev]"
sarquality download
sarquality measure
pytest
```

The figures: `pip install -e ".[figures]"`, then `python scripts/figures.py`. The archive comparison:
`python scripts/compare_factors.py`.

## Known limits

- One image of one satellite, taken in its first month. It says nothing about ICEYE images in general.
- The brightness constant rests on two reflectors that differ by 2.8 dB from each other. If they too lose
  energy, the true constant is smaller.
- Water vapour, tides and the ionosphere are not corrected. Together they are below about half a metre here.
- That the images from the first month are not calibrated yet is my reading. The file does not say so.

## Data and credits

- Radar image: ICEYE Open Data, CC BY 4.0 ([catalogue](https://iceye-open-data-catalog.s3.us-west-2.amazonaws.com/catalog.json)):
  scene `ICEYE_9QHN18_20260425T222259Z_9575687_X75_SM`.
- Reflectors: [JPL UAVSAR, Rosamond Calibration Array](https://uavsar.jpl.nasa.gov/cgi-bin/calibration.pl).
  [`scripts/get_survey.py`](scripts/get_survey.py) rebuilds the table for any day.
- Launch date: [eoPortal, ICEYE constellation](https://www.eoportal.org/satellite-missions/iceye-constellation).

The code was written with the help of an AI coding assistant. MIT licence.
