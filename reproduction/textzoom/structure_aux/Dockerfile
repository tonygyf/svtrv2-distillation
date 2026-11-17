FROM nvcr.io/nvidia/pytorch:25.12-py3
RUN pip install numpy==1.26.4 lmdb==3.0.0 opencv-python-headless==4.11.0.86 rapidfuzz==3.14.6 pyclipper==1.4.0 pyyaml==6.0.3 scikit-image==0.26.0 imageio==2.38.2 shapely==2.2.0 && pip install --no-deps imgaug==0.4.0
WORKDIR /workspace
RUN groupadd -g 1001 research && useradd -u 1001 -g 1001 -M -d /tmp research
