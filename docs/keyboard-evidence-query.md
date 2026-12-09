# Query a recorded keyboard observation

Open `index.html` in the extracted keyboard lookup package to choose the scene, frame and physical object. The viewer shows the full RGB, the region retrieved from that camera and the earlier images used to associate the part with the laptop. It works offline.

The same packet supports a local query.

```shell
python tools/query_observed_part.py --directory keyboard-lookup --scene 174549 --frame 376 --owner 51
python tools/query_observed_part.py --directory keyboard-lookup --scene 194304 --frame 549 --owner 93
```

The default `past_device` lookup checks the observation times against the query frame. In the first example the lookup returns current-camera pixels and the two earlier views that supported the identity. In the second it returns the last supporting views, frames 511 and 509, with zero currently visible pixels. A previously established device ID and a packet containing that recording are the inputs to this lookup.

The output is a localization aid. In the first example it covers 218 annotated keyboard pixels and 120 annotated pixels of the box below the laptop. The physical open map is published separately from those query masks. In an additional set of 29 withheld photos, three visible keyboards still lacked a correct device binding. Fifteen of 26 out-of-view photos had an earlier part record, and none returned a currently visible device.
