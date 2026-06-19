import os
import shutil

SOURCE = "dataset/archive/leapGestRecog"
DESTINATION = "processed_dataset"

os.makedirs(DESTINATION, exist_ok=True)

for person in os.listdir(SOURCE):

    person_path = os.path.join(SOURCE, person)

    if not os.path.isdir(person_path):
        continue

    # Skip nested duplicate folder
    if person == "leapGestRecog":
        continue

    for gesture in os.listdir(person_path):

        gesture_path = os.path.join(person_path, gesture)

        if not os.path.isdir(gesture_path):
            continue

        target_folder = os.path.join(
            DESTINATION,
            gesture
        )

        os.makedirs(target_folder, exist_ok=True)

        for image in os.listdir(gesture_path):

            src = os.path.join(
                gesture_path,
                image
            )

            dst = os.path.join(
                target_folder,
                f"{person}_{image}"
            )

            shutil.copy2(src, dst)

print("Dataset prepared successfully!")