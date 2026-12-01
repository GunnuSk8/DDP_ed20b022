import subprocess
import glob
import os



# Get all .ply files in the current directory
ply_files = glob.glob("*.ply")

# Path to your .exe (assuming it's in the current directory)
exe_path = os.path.join(os.getcwd(), "cgalOpenSurfaceReconstruction.exe")  # Replace with your actual .exe name

for ply_file in ply_files:
    # Run the .exe with the .ply file as argument
    result = subprocess.run([exe_path, ply_file])
    # Optionally, check result.returncode or handle errors here
