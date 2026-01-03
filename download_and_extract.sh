#!/bin/bash

# Download the US_Pictures.zip file from Zenodo
curl -L -o US_Pictures.zip "https://zenodo.org/records/7669442/files/US_Pictures.zip?download=1"

# Unzip the downloaded file
unzip US_Pictures.zip

# Move the extracted directory to Raw-Imageset
mv US_Pictures Raw-Imageset