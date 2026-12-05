"""Torch-free Fast CPU configuration shared by the GUI and native worker."""

FAST_CPU_DEFAULTS = dict(fast_cpu_mrstft="native-audiofft", fast_cpu_threads=0, fast_cpu_profile=False)
FAST_CPU_MRSTFT_CHOICES = ("native-audiofft", "native-pffft", "numpy")
