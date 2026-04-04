"""Package-facing data processing implementation."""

import os
import re

import pandas as pd


class DataDealer:
    @staticmethod
    def convert_md_to_txt(input_dir, output_dir):
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        for filename in os.listdir(input_dir):
            if not filename.endswith(".md"):
                continue
            input_path = os.path.join(input_dir, filename)
            output_path = os.path.join(output_dir, filename.replace(".md", ".txt"))

            with open(input_path, "r", encoding="utf-8") as infile, open(
                output_path, "w", encoding="utf-8"
            ) as outfile:
                lines = infile.readlines()
                for index, line in enumerate(lines):
                    if index + 1 < len(lines) and re.match(r"^-+$", lines[index + 1].strip()):
                        outfile.write(f"*{line.strip()}\n")
                    else:
                        outfile.write(line)

    @staticmethod
    def read_txt_files_to_dataframe(directory):
        data = []
        for filename in os.listdir(directory):
            if not filename.endswith(".txt"):
                continue
            filepath = os.path.join(directory, filename)
            with open(filepath, "r", encoding="utf-8") as file:
                content = file.read()
            title = os.path.splitext(filename)[0]
            data.append({"Title": title, "Content": content})

        return pd.DataFrame(data)

    @staticmethod
    def concatenate_text(examples):
        return {"text": examples["Title"] + " \n " + examples["Content"]}
