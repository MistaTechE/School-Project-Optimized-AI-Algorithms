import tkinter as tk
from tkinter import messagebox

#show popup that warns user of how long the program takes to run
def popup(minutes=5):
    #root window (hidden)
    root = tk.Tk()
    #hide the main window
    root.withdraw()

    #message
    #TODO Time program and enter how much time it takes here
    message = f"Warning: This program may take approximately X minutes. Please be patient."

    #show popup
    messagebox.showinfo(message)

    #destroy root after user clicks OK
    root.destroy()
