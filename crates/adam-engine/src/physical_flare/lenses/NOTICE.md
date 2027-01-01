# Lens prescriptions

The `.lens` files here come unchanged (but for their first comment line) from the flaresim
lens library by Eamonn Nugent and Steve Watts Kennedy, converted from the
photonstophotos.net Optical Bench. Each file names the patent its design comes from.

Gear Comp reads them in `physical_flare::optics::parse_flaresim`:

- The `semi_ap` column holds clear **diameters**. Read that way, every lens's widest
  f-number matches its name.
- The `coating` column is the converter's default, so the node's coating setting is used
  instead.
- Aspheric surfaces are given as their base spheres.
- Zooms are at a single focal length.

They are distributed under the MIT License:

```
MIT License

Copyright (c) 2026 Eamonn Nugent (space55/blackhole-rt)
Copyright (c) 2026 Steve Watts Kennedy (LocalStarlight/flaresim_nuke)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
