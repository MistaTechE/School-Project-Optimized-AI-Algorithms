import tkinter as tk

#show popup that warns user of how long the program takes to run
def popup():
    #main window
    root = tk.Tk()
    root.title("Processing Time Warning")
    root.geometry("400x180")
    root.resizable(False, False)

    #rainbow border
    canvas = tk.Canvas(root, width=400, height=180)
    canvas.pack(fill="both", expand=True)
    rainbow_colors = ["red", "orange", "yellow", "green", "blue", "indigo", "violet"]
    border_width = 4
    for i, color in enumerate(rainbow_colors):
        offset = i * border_width
        canvas.create_rectangle(
            offset, offset, 400-offset, 180-offset,
            outline=color, width=border_width
        )

    #text and button
    inner_frame = tk.Frame(canvas, bg="white")
    inner_frame.place(x=border_width*len(rainbow_colors),
                      y=border_width*len(rainbow_colors),
                      width=400 - 2*border_width*len(rainbow_colors),
                      height=180 - 2*border_width*len(rainbow_colors))

    #message
    message = f"Warning: This program may take up to 10 minutes.\nPlease be patient.\nClick OK to proceed."
    label = tk.Label(inner_frame, text=message, font=("Helvetica", 12), justify="center", bg="white")
    label.pack(expand=True, pady=10)

    #ok button to close popup
    ok_button = tk.Button(inner_frame, text="OK", command=root.destroy)
    ok_button.pack(pady=5)

    #center window
    root.eval('tk::PlaceWindow . center')
    root.mainloop()