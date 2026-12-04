from collections import Counter
from scipy.interpolate import interp1d
from scipy.signal import resample, resample_poly
import pandas as pd
import numpy as np
import pyedflib
import random
import re


##########################################################################################################
##########################################################################################################

# File for handling edf/edf+ files and for generating datasets from them


# Quick guide to the vocabulary used in this file:

    # Instance: Individual unit of data representing each of the examples that make up the dataset.
    #           In this domain, instances are made up of one or more signals of arbitrary duration.

    # Event: Instance of a special condition that is meant to be classified independently from the rest.
    #        Examples are apnea or hypopnea.

    # Record: Each of the edf/edf+ annotation files used to obtain instances



##########################################################################################################
##########################################################################################################




class dtHandler:

    # Constructor definition, with the following arguments:

        # n (int): Number of instances that make up the dataset

        # type_inst (dict): Proportion of instances of each class, e.g. {"normal": 0.5, "apnea": 0.25, "hypopnea": 0.25}.
        #                   Every key other than "normal" is an event type. If a key contains several words separated
        #                   by a space, all of them are grouped into the same class. Labels follow the order of the dictionary

        # s (int): Duration in seconds of the signals of each instance

        # m (string): Mode used to build the list of labels. The possible values are "instance" for one label
        #             per instance, or "timesteps" for one label per time step within each instance

        # n_timesteps (int): Number of values grouped into each time step when the instances are organized by time steps

        # name_signals ([string]): List with the names of the signals the instances will be built from

        # offset ({string: int}): Offset applied to each signal, indexed by signal name

        # start_event: Start of the event within the event instances. If None, the start is random, but the event is
        #              always complete within the instance. A tuple (min, max) gives a random start in seconds within
        #              that range, and an int gives a fixed start in seconds

        # mark ([string, [string]]): List where the first position is the annotation used to limit the range
        #                            in which events can be obtained ("" for no limit), and the second is a list
        #                            of annotations to avoid

        # shuffling (bool): Flag that indicates whether the instances of the dataset must have a random position

        # normalization ([string]): Normalization of each signal (related by position to name_signals). The possible
        #                           values are None, "local" or "global"

        # objective_freq (int): Frequency used for the resampling. If None, the highest frequency of the chosen signals is used
        
        # cover_range (int): Coverage margin (in seconds) that, together with mark, avoids selecting unwanted instances.
        #                    In particular, it avoids selecting instances that are close to unwanted ranges
        
        # clip_values ({string: float}): Minimum value allowed for each signal, indexed by signal name
        
        # resample_type ({string: string}): Resampling method for each signal, indexed by signal name. The possible
        #                                   values are "scipy", "linear" or None (polyphase filtering)


    def __init__(self, n, type_inst, s, m, n_timesteps, name_signals, offset, start_event, mark, shuffling, normalization,
                 objective_freq, cover_range, clip_values, resample_type):

        # Checking 
        if len(name_signals) != len(offset):
            raise ValueError("'name_signals' and 'offset' must have the same length."
                             f"\nname_signals = {len(name_signals)}, offset = {len(offset)}")

        if len(name_signals) != len(clip_values):
            raise ValueError("'name_signals' and 'clip_values' must have the same length."
                             f"\nname_signals = {len(name_signals)}, clip_values = {len(clip_values)}")

        # If the instances are organized by time steps, n_timesteps must have a value
        if m == "timesteps" and n_timesteps is None:
            n_timesteps = 1

        if n_timesteps is not None and int(s * objective_freq) % n_timesteps != 0:
            raise ValueError(f"Value for n_timesteps ({n_timesteps}) and length of "
                             f"instances ({int(s * objective_freq)}) must be divisible")

        self.n = n
        self.s = s
        self.m = m
        self.n_timesteps = n_timesteps
        self.name_signals = name_signals
        self.offset = offset
        self.type_inst = type_inst
        self.mark = mark
        self.shuffling = shuffling
        self.normalization = normalization
        self.start_event = start_event
        self.objective_freq = objective_freq
        self.cover_range = cover_range
        self.clip_values = clip_values
        self.resample_type = resample_type

        self.signals = []
        self.annot = None

        # Historic made of a list of pairs, where each pair holds the name of the file the instance
        # comes from and the moment (in minutes) at which it starts
        self.historic = []
        self.archive = None

        # List to use when labels per time step are wanted
        self.event_per_instance = []

        # We keep the names of the events to obtain
        self.events = [k for k in type_inst.keys() if k != "normal"]


###########################################################################################################

# Section for defining the Signal class

###########################################################################################################

    class Signal:

        def __init__(self):
            self.name = None
            self.freq = 0
            self.values = []
            self.offset = 0


###########################################################################################################

# Section for defining the Annot class

###########################################################################################################

    class Annot:

        def __init__(self):
            self.onsets = []
            self.durations = []
            self.descriptions = []


###########################################################################################################

# Section for handling edf files

###########################################################################################################


    def pick_signal(self, arch_name, times=None):

        """
        Isolates and stores a signal/set of signals from an edf file.


        Parameters:

            arch_name (str): Path to the edf/edf+ file.

            times (list) (opt): List of two values, which represent the initial and final period to isolate.


        Outputs:

            None. The chosen signals (Signal objects, with their name, frequency, values and offset) are stored in
            self.signals. If not limited by the variable times, the values of the signals take their full duration.


        Considerations:

            The full set of samples of the signal is always returned. The number of values can vary enormously
            depending on the frequency of each signal for the same time.

        """

        try:

            # Open the requested edf file
            edf_file = pyedflib.EdfReader(arch_name)

            # Get all the available labels
            signal_labels = edf_file.getSignalLabels()

            # List to store the signals
            signals = []

            # Go through the desired names and extract their signals
            for label in self.name_signals:

                if label not in signal_labels:
                    print(f"Label not found: {label}")
                    continue

                # Signal object that stores all the information about the signal
                signal = self.Signal()
                signal.name = label

                # Get the values of the signal from its index in the file
                index = signal_labels.index(label)
                signal.values = edf_file.readSignal(index)

                # Get the sampling frequency and the offset of the signal
                signal.freq = edf_file.getSampleFrequency(index)
                signal.offset = self.offset[label]

                # If the signal must be limited to a certain period of time...
                if times:

                    t_start, t_end = times

                    # Convert the time to indices and trim the previously selected signal
                    signal.values = signal.values[int(t_start * signal.freq):int(t_end * signal.freq)]

                # Add each signal to the general list
                signals.append(signal)

            edf_file.close()

            self.signals = signals

        # If the edf could not be used, the exceptions are raised
        except (FileNotFoundError, OSError):
            print(f"File not found at the indicated place: {arch_name}")
            raise


    def pick_annot(self, edf_path, csv_path="", keywords=None):

        """
        Obtains the annotations of an edf file according to what is specified by csv_path and keywords.


        Parameters:

            edf_path (str): Path to the edf+ file to extract the annotations from.

            csv_path (str) (opt): Output path where a csv file with the obtained annotations is created.

            keywords (list) (opt): List of keyword(s) to look for in the descriptions (case-insensitive).


        Outputs:

            Annot object with the start (onsets), duration, and description of the events marked as keywords.
            If keywords is empty, it contains all the annotations of the file. If a path is given in csv_path,
            the corresponding csv file is also created.

        """

        try:
            annot = self.Annot()

            # The annotations are read with EdfReader
            edf = pyedflib.EdfReader(edf_path)
            onsets, durations, descriptions = edf.readAnnotations()
            edf.close()

            df = pd.DataFrame({
                'onset': onsets,
                'duration': durations,
                'description': descriptions
            })

            # If we want to filter by keywords:
            if keywords:

                # Keywords separated by a space (e.g. "apnea hypopnea") are split, so that both types of events
                # are searched (they form the same class). Underscores stand for spaces inside a single keyword
                keywords = [item.replace("_", " ") for key in keywords for item in key.split()]

                # A regular expression is created to look for the keywords
                pattern = "|".join(re.escape(key) for key in keywords)

                # Filter by descriptions that contain any of them
                df = df[df['description'].str.contains(pattern, case=False, na=False)]

            # If a path has been specified, the corresponding csv is created
            if csv_path:
                df.to_csv(csv_path + ".csv", index=False)
                print(f"Filtered annotations saved in: {csv_path}")

            annot.onsets, annot.durations, annot.descriptions = df["onset"], df["duration"], df["description"]

            return annot

        except Exception as e:
            print(f"Error while processing the EDF file: {e}")
            raise

###########################################################################################################

# Section for signal manipulation

###########################################################################################################


    def _mark_signals(self, arch_name_annot):

        """
        Limits certain ranges of the signals that are not of interest, returning a set of forbidden areas
        that cannot be used when collecting normal events.


        Parameters:

            arch_name_annot (string): Path of the edf the annotations are obtained from. The information about what
                                      to limit comes from self.mark:

                - mark[0]: Annotation used to cut the signals (e.g. lights on/off)

                - mark[1]: List of annotations that must be filtered out of the signals (e.g. stage W)


        Outputs:

            forbidden_ranges (set): Indices of the samples that cannot be used.


        Considerations:

            When cutting the signals, it is assumed that only two annotations have to be extracted: the initial
            and the final cut. The first and last occurrences are used.
        """

        forbidden_ranges = set()


        # The first position of mark is the cut, i.e. the annotation the signals are limited by
        if self.mark[0]:

            # Get the annotations with the description designated for cutting the signals
            annot_cut = self.pick_annot(arch_name_annot, keywords=[self.mark[0]])

            # The values are converted to a list for ease of handling
            onsets = annot_cut.onsets.tolist()

            # The first and last moments of the annotations are the initial and final instants of the cut
            init_idx = int(onsets[0] * self.objective_freq)
            final_idx = int(onsets[-1] * self.objective_freq)

            # Length of the first signal (all of them must have the same one)
            total_len = len(self.signals[0].values)

            # Add the indices before and after the cut to the set
            forbidden_ranges.update(range(0, init_idx))
            forbidden_ranges.update(range(final_idx, total_len))


        # The second is the purge, which marks the areas that must not be chosen as normal events
        if self.mark[1]:

            # Get the annotations with the description designated for purging the signals
            annot_purge = self.pick_annot(arch_name_annot, keywords=self.mark[1])

            # Each unwanted period is added one by one
            for ons, dur in zip(annot_purge.onsets, annot_purge.durations):

                # The cover_range avoids taking instances that come right after an abrupt change in the hypnogram.
                # E.g.: not taking an instance that comes immediately after stage W
                start_idx = int((ons - self.cover_range) * self.objective_freq)
                end_idx = int((ons + dur + self.cover_range) * self.objective_freq)

                forbidden_ranges.update(range(start_idx, end_idx))

        return forbidden_ranges


    def clip_signals(self):
        """
        Clips the signals (values below a threshold are changed to that minimum).

        """

        for signal in self.signals:

            clip_val = self.clip_values.get(signal.name)

            if clip_val is not None:

                # As the method modifies the values attribute of each Signal object, no return is needed
                signal.values = np.clip(signal.values, clip_val, None).tolist()


    def _normalize_instances(self, instances):

        """
        Normalizes instances to [-1, 1]

        - local: per signal within each instance
        - global: per signal type using all the instances
        """

        x = np.array(instances)  # (n_instances, n_signals, n_timesteps)

        normalized_values = []

        for i in range(x.shape[1]):

            # Values of a single signal for all the instances
            values = x[:, i, :]
            mode = self.normalization[i]

            if mode is None:
                normalized_values.append(values)
                continue

            elif mode == "local":
                min_vals = values.min(axis=1, keepdims=True)
                max_vals = values.max(axis=1, keepdims=True)

            elif mode == "global":
                min_vals = values.min(keepdims=True)
                max_vals = values.max(keepdims=True)

            else:
                raise ValueError(f"Unknown normalization '{mode}'. It must be None, 'local' or 'global'")

            # Avoid division by zero
            denom = max_vals - min_vals
            denom[denom == 0] = 1

            normalized_values.append(2 * (values - min_vals) / denom - 1)

        # Rebuild the tensor (n_instances, n_signals, n_timesteps)
        return np.stack(normalized_values, axis=1)


    def _rescale_signals(self):

        """
        Rescales the signals to the desired frequency. Both upsampling and downsampling are allowed.


        Outputs:

            None. The signals in self.signals are modified so that all of them have the same number of values.
        """

        # Target frequency
        if self.objective_freq is None:
            self.objective_freq = self.max_freq

        for signal in self.signals:

            interp_type = self.resample_type.get(signal.name)

            # If the frequency already matches, nothing has to be done to the signal
            if int(signal.freq) == self.objective_freq:
                continue

            # Otherwise, we compute the number of samples the final signal must have
            old_len = len(signal.values)
            new_len = int(round(old_len * self.objective_freq / signal.freq))

            # The resampling is done and the new data are set in the signal
            if interp_type == "scipy":
                signal.values = resample(signal.values, new_len)

            elif interp_type == "linear":
                t_original = np.arange(old_len)
                t_new = np.linspace(0, old_len - 1, new_len)
                signal.values = interp1d(t_original, signal.values, kind='linear')(t_new).tolist()

            elif interp_type is None:
                signal.values = resample_poly(signal.values, up=self.objective_freq, down=signal.freq)

            else:
                raise ValueError(f"Unknown resample type '{interp_type}'. It must be 'scipy', 'linear' or None")

            # Adjust the offset and the frequency of the signal
            signal.offset = int(round(signal.offset * self.objective_freq / signal.freq))
            signal.freq = self.objective_freq


    def change_domain_instances(self, instances):
        """
        Changes the domain the instances are structured by: if they are divided by their signals, it organizes
        them by time steps and vice versa.

        - Example (instance made of two signals with 3 time steps):

            - Organized by signals: [[1,2,3],[4,5,6]]

            - Organized by steps: [[1, 4], [2,5], [3,6]]

        - Parameters:

            - instances: Instances to transform
        """

        # By transposing the signals, each tuple becomes a time step and vice versa
        return np.array(instances).transpose(0, 2, 1)


###########################################################################################################

# Section for dataset generation

###########################################################################################################

    def _set_labels(self, instances):

        # We count how many instances of each type there are, to know where to start placing the '1's
        total = len(instances)
        n_events = total - int(self.n * self.type_inst["normal"])
        n_normal = total - n_events

        # A matrix of zeros is created as our base
        steps_per_instance = int(self.objective_freq * self.s)
        labels = np.zeros((total, steps_per_instance), dtype=int)

        # Iterate over the events
        for i in range(n_events):

            # Extract the times
            event_start, duration = self.event_per_instance[i]

            # Compute the start and end indices from the frequency.
            # The offset has already been multiplied beforehand
            start_idx = int(event_start)
            end_idx = int(event_start + duration * self.objective_freq)

            # The event instances come after the normal ones
            labels[n_normal + i, start_idx:end_idx] = 1


        # Readjust the groups of time steps in case self.n_timesteps != 1
        if self.n_timesteps != 1:

            # Number of groups that will be needed
            n_groups = steps_per_instance // self.n_timesteps

            # Reshape both arrays
            labels = labels.reshape(total, n_groups, self.n_timesteps)
            instances = instances.reshape(total, n_groups, self.n_timesteps)

            # If at least half of the values of a group are 1, the label of that group is 1
            labels = (np.mean(labels, axis=2) >= 0.5).astype(int)

        return instances, labels


    def _collect_normal_instances(self, event_ranges):

        """
        Isolates, collects, and adds normal event instances to the dataset


        Parameters:

            event_ranges (set): Set with each one of the time instants considered as an event


        Outputs:

            normal_instances (list): List containing the normal instances (list of lists with specific sections of signals)
            normal_labels (list): List of normal labels (0) for each instance
        """

        # Lists where the normal instances and their labels are stored
        normal_instances = []
        normal_labels = []

        # Base position that is iterated to check whether a range can be selected as a normal instance
        pos = 0

        # Sample margin to move between different instances
        window_margin = int(self.s * self.objective_freq)

        # Maximum position at which normal events can be obtained
        max_pos = len(self.signals[0].values) - window_margin

        # Number of normal instances that are required
        n_normal = int(self.type_inst.get("normal", 0) * self.n)

        # The loop goes on until the required number of instances is obtained
        while len(normal_instances) < n_normal and pos <= max_pos:

            # The sampling window is computed
            window = range(pos, pos + window_margin)

            # If it overlaps with event zones, checked through the previously defined set,
            # we jump to the next iteration position
            if not event_ranges.isdisjoint(window):
                pos += window_margin
                continue

            # Loop to obtain values for all the signals involved
            signals_instance = []
            for signal in self.signals:

                # As the signals have been previously rescaled, all of them have the same number of samples for the
                # chosen time interval. Thanks to this, we only need to take the time margin multiplied by the
                # imposed frequency, i.e. the highest one, and add the offset of each signal
                start_idx = pos + signal.offset
                signals_instance.append(signal.values[start_idx:start_idx + window_margin])

            # The newly created instance is added, and the position is moved forward
            normal_instances.append(signals_instance)
            normal_labels.append(0)  # Normal label

            # We want to store which file each instance comes from and when it happens, to keep traceability
            self.historic.append([self.archive, pos / (self.objective_freq * 60)])

            pos += window_margin

        return normal_instances, normal_labels


    def _collect_event_instances(self, event_ranges):
        """
        Isolates, collects and adds special event instances to the dataset


        Parameters:

            event_ranges (list): List with the start, duration and description of all the events


        Outputs:

            total_event_instances (list): List with all the trimmed instances
            event_labels (list): List with the label corresponding to each instance
        """

        window_length = int(self.s * self.objective_freq)

        # The list of all the event instances and their labels
        total_event_instances = []
        event_labels = []

        # We go through the different types of events to add
        for i, (event_type, perc) in enumerate(self.type_inst.items()):

            # As we are collecting event instances, the normal class is skipped
            if event_type == "normal":
                continue

            # For cases with two keywords separated by a space, meaning that both events
            # are wanted as part of the same class
            keywords = event_type.lower().split()

            # We filter the events that match the type (ignoring upper/lower case)
            specific_events_list = [
                (onset, dur) for onset, dur, desc in event_ranges
                if any(k in desc.lower() for k in keywords)
            ]

            # The search for each class of instances is initialized. If there are not enough events with the
            # required characteristics, we keep the valid ones and the execution goes on
            pos = 0
            n_collected = 0
            n_required = round(self.n * perc)

            while n_collected < n_required and pos < len(specific_events_list):

                # The start and end of the event are computed, as well as the maximum applicable offset
                # (how much of the instance will not belong to the event itself)
                onset, duration = specific_events_list[pos]
                event_start = int(onset * self.objective_freq)
                event_end = int((onset + duration) * self.objective_freq)
                max_offset = window_length - (event_end - event_start)

                # If the maximum offset is below 0, the duration of the event is longer than the
                # time frame, so it cannot be used in the dataset
                if max_offset < 0:
                    pos += 1
                    continue

                # The offset to use is computed. If no value is given when defining dtHandler,
                # it is random for each instance
                if self.start_event is None:
                    offset = random.randint(0, max_offset)

                elif isinstance(self.start_event, tuple):
                    offset = int(random.randint(self.start_event[0], self.start_event[1]) * self.objective_freq)

                elif isinstance(self.start_event, int):
                    offset = int(self.start_event * self.objective_freq)

                else:
                    raise ValueError("start_event must be None, a tuple (min, max) or an int")

                # Based on the obtained offset, the section of the signals to trim is computed
                window_start = event_start - offset
                window_end = window_start + window_length

                # Check that the range is valid
                if window_start < 0 or window_end > len(self.signals[0].values):
                    pos += 1
                    continue

                # Trim the signals
                signals_instance = [signal.values[signal.offset + window_start: signal.offset + window_end]
                                    for signal in self.signals]

                # Save the instance and its label
                total_event_instances.append(signals_instance)
                event_labels.append(i)
                n_collected += 1

                # We store when each event starts, in minutes so that it is more readable
                self.historic.append([self.archive, window_start / (60 * self.objective_freq)])

                # If labels per time step are wanted, we must know at which exact moment
                # the events happen within the instance
                if self.m == "timesteps":
                    self.event_per_instance.append([offset, duration])

                pos += 1

        return total_event_instances, event_labels


    def _generate_instances(self, marked_areas):

        """
        Creates the instances of the dataset and includes them, as well as the corresponding labels


        Parameters:

            marked_areas (set): Invalid values for both normal and event instances


        Outputs:

            instances (list): List of instances of the dataset (list of lists of sections of signals).

            labels (list): List of labels (0: normal, 1: event), aligned with the instances.

        """

        # To differentiate the regions with an event from the normal ones, the former are grouped in this set
        anom_points = list(zip(self.annot.onsets, self.annot.durations, self.annot.descriptions))

        event_ranges = set()
        for onset, dur, _ in anom_points:
            event_ranges.update(range(int(onset * self.objective_freq), int((onset + dur) * self.objective_freq)))

        # Possible time ranges that must not be used as part of normal instances are added
        event_ranges.update(marked_areas)

        # The normal instances and labels are obtained
        instances, labels = self._collect_normal_instances(event_ranges)

        # The same is done for the event instances
        event_instances, event_labels = self._collect_event_instances(anom_points)

        # The lists of instances and labels are completed with the event ones
        instances.extend(event_instances)
        labels.extend(event_labels)

        # The instances are normalized
        instances = self._normalize_instances(instances)

        # If the labels are wanted per time step, the list of labels is rewritten
        if self.m == "timesteps":

            # The format needs to be reordered so that the domain is the one of the time steps
            instances = self.change_domain_instances(instances)

            # Instances and labels are adjusted to the dimensions that are sought
            instances, labels = self._set_labels(instances)

        return instances, labels


    def create_dataset(self, arch_name, arch_name_annot):


        """
        Creates different types of datasets from edf files.


        Parameters:

            arch_name (str): Path to the edf file.

            arch_name_annot (str): Path to the annotations edf file.


        Outputs:

            instances ([[float]]): Instances of the dataset (list of lists of sections of signals).

            labels ([int]): List of labels (0: normal, 1: anomalous), aligned with the instances.

        """

        # First, all the signals that matter for the creation of the dataset are isolated and stored
        self.pick_signal(arch_name)

        # The highest frequency of all the signals is obtained
        self.max_freq = max(sig.freq for sig in self.signals)

        # In case the signals must be clipped
        self.clip_signals()

        # All the signals are rescaled so that they have the same duration
        self._rescale_signals()

        # The annotations of the events to classify are also collected
        self.annot = self.pick_annot(edf_path=arch_name_annot, keywords=self.events)

        # In case we want to mark certain ranges of the signals to avoid selecting events from them:
        marked_areas = set()
        if self.mark:
            marked_areas = self._mark_signals(arch_name_annot)

        # The general function that coordinates the obtention of instances is called
        instances, labels = self._generate_instances(marked_areas)

        # At this point we have both the dataset and the list of labels. If both lists must be mixed, shuffle them
        if self.shuffling:

            # First, pairs of instances and labels are created. This way, after the shuffling they stay correctly matched
            combined = list(zip(instances, labels))
            random.shuffle(combined)

            # Then they are separated, so both lists keep their positions correctly
            instances, labels = map(list, zip(*combined))

        return [np.array(instances), np.array(labels)]


    def create_joint_dataset(self, arch_name_list, arch_name_annot_list):
        """
        Creates a large dataset by combining instances extracted from different edf files.

        Parameters:

            arch_name_list (list): List of paths to the edf files.

            arch_name_annot_list (list): List of paths to the annotations edf files.


        Outputs:

            global_instances (list): List of instances of the dataset (lists of lists of sections of signals).

            global_labels (list): List of labels (0: normal, 1: anomalous), aligned with the instances.

        Conditions:

            arch_name_list and arch_name_annot_list must have the same size, and their positions must be correlated.
        """

        if len(arch_name_list) != len(arch_name_annot_list):
            raise ValueError("'arch_name_list' and 'arch_name_annot_list' must have the same length.")

        # The lists that will store all the instances and labels are created
        global_instances = []
        global_labels = []

        # create_dataset is called for each position of the list of files and annotation edf files
        for arch_name, arch_name_annot in zip(arch_name_list, arch_name_annot_list):

            # We keep the name of the file for the historic
            self.archive = arch_name.rsplit("/", 1)[-1]

            # The signals and annotations variables are reinitialized to avoid hidden dependencies between
            # different files
            self.annot = None
            self.signals = []
            self.event_per_instance = []

            # The instances and labels of a single file are extracted...
            instances, labels = self.create_dataset(arch_name, arch_name_annot)

            if self.m == "instance":
                print(f"\nUseful instances per classes for archive {arch_name}: {Counter(labels)}\n")

            # And added to the global lists
            global_instances.extend(instances)
            global_labels.extend(labels)

        return global_instances, global_labels


###########################################################################################################

# Section for dataset reading/manipulation

###########################################################################################################


    def attach_datasets(self, dt_instances, dt_labels):
        """
        Joins instances and labels of multiple datasets, making sure the positional correspondence is kept.

        Parameters:
            dt_instances ([]): List of lists with the instances of the datasets.
            dt_labels ([]): List of lists with the corresponding labels.

        Returns:
            tuple: (unified list of instances, unified list of labels)
        """

        if len(dt_instances) >= 2 and len(dt_labels) == len(dt_instances):

            dt_inst_final = []
            dt_lab_final = []

            for inst_list, lab_list in zip(dt_instances, dt_labels):
                dt_inst_final.extend(inst_list)
                dt_lab_final.extend(lab_list)

            return dt_inst_final, dt_lab_final

        else:
            print("Not enough instances/labels lists or mismatched lengths.")
            return [], []


    def filter_by_labels(self, instances, labels, target_labels, max_count=None):
        """
        Limits the number of instances of certain labels to max_count.

        Parameters:
            instances (list[list]): List of instances.
            labels (list[int]): List of the corresponding labels.
            target_labels (list[int]): Labels to limit.
            max_count (int, optional): Maximum number of instances per label.
                                    If None, self.n is used.

        Returns:
            tuple: (new_instances, new_labels)
        """
        if max_count is None:
            max_count = self.n

        # Counters for each label of target_labels
        counters = {label: 0 for label in target_labels}

        # Lists where the filtered instances and labels are stored
        new_instances = []
        new_labels = []

        # We go through all the labels and instances
        for lab, inst in zip(labels, instances):

            if lab in target_labels:

                # If max_count is exceeded, the instance is discarded
                if counters[lab] >= max_count:
                    continue

                counters[lab] += 1

            # Labels outside target_labels are always kept
            new_labels.append(lab)
            new_instances.append(inst)

        return new_instances, new_labels


    def delete_class(self, instances, labels, target_labels):

        """
        Removes the instances and labels of the selected classes

        Parameters:
            instances (list[list]): List of instances.
            labels (list[int]): List of the corresponding labels.
            target_labels (list[int]): Labels of the classes to remove

        Returns:
            instances and labels (as arrays) without those classes
        """

        # A set is created from the target labels to remove
        target_labels = set(int(l) for l in target_labels)

        # Instances and labels are navigated together, keeping those whose label is not in the set
        kept = [(inst, int(lab)) for inst, lab in zip(instances, labels) if int(lab) not in target_labels]

        return np.array([inst for inst, _ in kept]), np.array([lab for _, lab in kept])


    def convert_to_csv(self, X, y, name="dataset_to_csv.csv"):
        """
        Converts a dataset X into a csv file, where the rows are the
        instances and the columns each of their time steps.

        Each value is expressed as a proportion of the total sum
        of its instance.

        The last column is the label associated with the instance.

        Parameters:

            X ([]): Dataset to convert
            y ([]): List of labels
            name (string): Name of the csv file to generate

        Preconditions:
            The list must be organized by instances, not by time steps.
        """

        # If the dataset is organized by time steps, transpose it first
        if self.m == "timesteps":
            X = self.change_domain_instances(X)

        # Remove the intermediate dimension
        if len(X.shape) == 3:
            X = X[:, 0, :]

        # Sum of each instance
        row_sums = X.sum(axis=1, keepdims=True)

        df = pd.DataFrame(X / row_sums)

        # Add the labels
        df["label"] = y

        # Save the csv
        df.to_csv(name, index=False)

        print(f"Dataset exported to {name}")