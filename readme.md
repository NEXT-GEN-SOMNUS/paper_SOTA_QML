# dataset_handling: dataset generation from EDF/EDF+ recordings

`dataset_handling` is a program developed for building labelled datasets for event detection (e.g. apnea/hypopnea) from EDF/EDF+ polysomnography recordings and their annotation files. It reads the chosen signals, brings them to a common sampling frequency, extracts fixed-length windows around the annotated events and from event-free regions, returning them as NumPy arrays ready for machine learning training. Any EDF/EDF+ files with annotations can be used.

## Features

- Reads several signals per instance and resamples them to one frequency (`scipy` FFT resampling, linear interpolation or polyphase filtering, chosen per signal).

- Event instances: windows of `s` seconds that always contain the whole event, with random, fixed or
  ranged event position inside the window.

- Normal instances: consecutive windows with no event inside, optionally restricted to the part of the night between two annotations (e.g. lights off/on) and excluding annotated periods (e.g. stage W) with a safety margin.

- Several event classes, with the proportion of each one set by the user.

- Two labelling modes: one label per instance, or one label per time step.

- Optional clipping, per-signal normalization to [-1, 1] (local or global) and shuffling.

- Helpers to merge datasets, cap or remove classes and export to csv.

## Requirements

- Python 3

- `numpy`, `pandas`, `scipy`, `pyedflib`. 

- Last library is necessary only for EDF/EDF+ files. Code can be adapted to other domains by replacing the input functions `pick_signal` and `pick_annot`.


- The module is a single file (`dt_handler.py`). Put it on your Python path and import it:

```python
from dt_handler import dtHandler
```

## Quick start

- The entire file is designed to be managed by defining an object of the dtHandler class, which will internally handle both functions and properties of the Signal and Annot subclasses. 

- Descriptions for each atribute and function are provided in the main file.


```python
import random
import numpy as np
from dt_handler import dtHandler

random.seed(0)  # window positions and shuffling use Python's `random`

handler = dtHandler(
    n=1000,                                               # instances requested PER RECORD
    type_inst={"normal": 0.5, "apnea": 0.25, "hypopnea": 0.25},
    s=60,                                                 # seconds per instance
    m="instance",                                         # one label per instance
    n_timesteps=None,
    name_signals=["SpO2", "Airflow"],                     # adapt to the labels in your EDF files
    offset={"SpO2": 0, "Airflow": 0},
    start_event=None,                                     # random position, event always complete
    mark=["", []],                                        # no cut, no excluded annotations
    shuffling=True,
    normalization=["global", "local"],
    objective_freq=10,                                    # Hz, common frequency of all signals
    cover_range=30,
    clip_values={"SpO2": 50, "Airflow": None},            # None = no clipping
    resample_type={"SpO2": "linear", "Airflow": "scipy"},
)

X, y = handler.create_dataset("record_1.edf", "record_1_annotations.edf")
print(X.shape, y.shape)    # (n_instances, n_signals, 600), (n_instances,)
```

## Examples

### Several records into one dataset

```python
edf_files = ["rec_1.edf", "rec_2.edf", "rec_3.edf"]
annot_files = ["rec_1_annot.edf", "rec_2_annot.edf", "rec_3_annot.edf"]   # same order as edf_files

X, y = handler.create_joint_dataset(edf_files, annot_files)
X, y = np.array(X), np.array(y)

np.save("instances.npy", X)
np.save("labels.npy", y)

# Where does each instance come from? [file name, start in minutes]
print(handler.historic[:3])
```

`n` is applied to every record, so the joint dataset can have up to `n * number_of_records` instances. Use
`filter_by_labels` (below) to cap the size of each class afterwards.

### Restricting the usable part of the night

```python
handler = dtHandler(
    ...,
    mark=["Lights", ["Wake"]],   # keep only between the first and last "Lights" annotation,
    cover_range=30,              # and keep normal windows 30 s away from any "Wake" period
)
```

`mark[0]` is an annotation whose first and last occurrences delimit the usable part of the recording
(e.g. lights off/on). `mark[1]` is a list of annotations whose periods must not be used for normal instances.
Annotation names are matched as case-insensitive substrings of the description.

### Grouping several annotations into one class

Separate the annotation names with a space in the key of `type_inst`. All of them form a single class:

```python
type_inst = {"normal": 0.5, "apnea hypopnea": 0.5}
```

### One label per time step

```python
handler = dtHandler(
    n=500,
    type_inst={"normal": 0.5, "apnea hypopnea": 0.5},
    s=30,
    m="timesteps",
    n_timesteps=1,                 # values grouped in each time step
    name_signals=["Airflow"],
    offset={"Airflow": 0},
    start_event=None,
    mark=[],
    shuffling=True,
    normalization=["local"],
    objective_freq=10,
    cover_range=30,
    clip_values={"Airflow": None},
    resample_type={"Airflow": "scipy"},
)

X, y = handler.create_dataset("record_1.edf", "record_1_annotations.edf")
print(X.shape, y.shape)    # (n_instances, 300, 1), (n_instances, 300)
```

In this mode `y[i, t] = 1` when time step `t` belongs to the event, and 0 otherwise.

### Post-processing helpers

```python
# Merge datasets keeping the instance-label correspondence
X, y = handler.attach_datasets([X_a, X_b], [y_a, y_b])

# Keep at most 2000 instances of class 0 (other classes untouched)
X, y = handler.filter_by_labels(X, y, target_labels=[0], max_count=2000)

# Remove a class (returns arrays)
X, y = handler.delete_class(X, y, target_labels=[2])

# Swap between "by signals" and "by time steps" layouts
X_t = handler.change_domain_instances(X)
```


## Notes and limitations

- If a record does not have enough valid events or event-free windows, you get fewer instances than requested. The generator keeps the valid ones and continues.

- `"timesteps"` labels are binary: any event class is labelled 1.

- `n_timesteps > 1` only works with a single signal.

- Annotation names in `type_inst` must not contain underscores: a key such as `"central_apnea"` finds no events.

- `historic` is stored in the order the instances are generated and is **not** shuffled together with the instances, so after `shuffling=True` it no longer matches positions.

- Python's `random` module drives window positions and shuffling. Call `random.seed(...)` before generating for reproducible datasets.

- All selected signals must be present in the file. Missing labels are skipped with a message, which then changes the number of signals.

## Data availability

The recordings used in the associated study cannot be redistributed. Use your own EDF/EDF+ files and adapt `name_signals` and the annotation names to your database.
