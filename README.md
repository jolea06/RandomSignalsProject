# ECE 5523 Random Signals Project — Setup and Execution
# Team: Dayvon “Mac” McCarrell, Jole Atkinson, Spencer King

## 1. Download the project files

Download the Python source files for the Kalman, Wiener, and LMS filtering experiments. Keep the original filenames and folder structure so that scripts can import their supporting modules correctly.

## 2. Install Python

Download and install Python 3 from https://www.python.org/downloads/.

On Windows, select the option to add Python to PATH if available.

Open Terminal (macOS/Linux) or PowerShell (Windows) and navigate to the downloaded project folder:

```sh
cd "path/to/project/folder"
```

## 3. Install the required packages

Create a virtual environment and install the main scientific computing packages.

**macOS/Linux:**

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy scipy matplotlib
```

**Windows (PowerShell):**

```powershell
py -3 -m venv .venv
.venv\Scripts\python.exe -m pip install numpy scipy matplotlib
```

If a `requirements.txt` file is supplied with an experiment, also install its dependencies using `python -m pip install -r requirements.txt` (on Windows, use `.venv\Scripts\python.exe` instead of `python`). Run this command from the folder containing that requirements file, or specify its path.

## 4. Run the experiments

Run the main Python script for each experiment individually from the appropriate project folder. Replace `script_name.py` with the actual filename of the experiment's entry-point script.

**macOS/Linux (with the virtual environment activated):**

```sh
python script_name.py
```

**Windows (from the project folder):**

```powershell
.venv\Scripts\python.exe script_name.py
```

If the script is in a subfolder, provide its relative path in the command. Repeat for the desired Kalman, Wiener, and LMS experiments. Supporting modules that are only imported by other scripts do not need to be executed separately.

## 5. View the results

Depending on the experiment, performance metrics may be printed in the terminal, figures may open in separate windows, and generated audio or image files may be saved to disk. Close plot windows when necessary to allow execution to continue. Larger simulations may take some time to complete.
