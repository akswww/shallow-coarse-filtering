import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import pandas as pd
import json
import glob

FOLDER_PATH = "results/llama-3.1-8b-instruct-twostage-layer-13-1024-r1.65-f4-schedv1-w32/"
MODEL_NAME = "llama-3.1-8b-instruct-twostage-layer-13-1024-r1.65-f4-schedv1-w32"

def main():
    plt.rcParams.update({'font.size': 23})
    folder_path = FOLDER_PATH
    if("/" in folder_path):
        model_name = folder_path.split("/")[-2]
    else: model_name = MODEL_NAME
    print("model_name = %s" % model_name)

    json_files = glob.glob(f"{folder_path}*.json")

    data = []

    for file in json_files:
        with open(file, 'r') as f:
            json_data = json.load(f)
            document_depth = json_data.get("depth_percent", None)
            context_length = json_data.get("context_length", None)
            model_response = json_data.get("model_response", None).lower()
            needle = json_data.get("needle", None).lower()
            expected_answer = "eat a sandwich and sit in Dolores Park on a sunny day.".lower().split()
            score = len(set(model_response.split()).intersection(set(expected_answer))) / len(expected_answer)
            data.append({
                "Document Depth": document_depth,
                "Context Length": context_length,
                "Score": score
            })

    df = pd.DataFrame(data)
    locations = list(df["Context Length"].unique())
    locations.sort()

    print(df.head())
    print("Overall score %.3f" % df["Score"].mean())

    pivot_table = pd.pivot_table(df, values='Score', index=['Document Depth', 'Context Length'], aggfunc='mean').reset_index()
    pivot_table = pivot_table.pivot(index="Document Depth", columns="Context Length", values="Score")

    cmap = LinearSegmentedColormap.from_list("custom_cmap", ["#F0496E", "#EBB839", "#0CD79F"])

    f = plt.figure(figsize=(17.5, 8))
    
    heatmap = sns.heatmap(
        pivot_table,
        vmin=0, vmax=1,
        cmap=cmap,
        cbar_kws={'label': 'Score'},
        linewidths=0.5,
        linecolor='grey',
        linestyle='--'
    )


    model_name_ = MODEL_NAME
    plt.title(f'Pressure Testing {model_name_} \nFact Retrieval Across Context Lengths ("Needle In A HayStack")')
    plt.xlabel('Token Limit')
    plt.ylabel('Depth Percent')
    plt.xticks(rotation=45)
    plt.yticks(rotation=0)
    plt.tight_layout()


    save_path = "results/%s.pdf" % model_name
    print("saving at %s" % save_path)
    plt.tight_layout(pad=1.01)
    plt.savefig(save_path)


if __name__ == "__main__":
    main()
