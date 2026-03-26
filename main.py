import sys
sys.path.append("src")

import config
from data_loader import get_data_for_generation
from generator import LLMGenerator
from utils import save_generations
from evaluate import evaluate_experiment

def main():
    print("Загрузка данных...")
    data = get_data_for_generation(num_samples=20)
    references = [entry["reference_paragraph"] for entry in data]

    print("Инициализация генератора (загрузка модели)...")
    generator = LLMGenerator()

    results = {}
    for exp_name, exp_config in config.EXP_TYPES.items():
        print(f"\n--- Эксперимент: {exp_name} ---")
        generated = generator.generate_batch(data, exp_name)
        save_generations(data, generated, exp_config["output_file"])
        print(f"Сохранено в {exp_config['output_file']}")

        print("Оценка...")
        scores = evaluate_experiment(exp_config["output_file"], references)
        results[exp_name] = scores
        print("Метрики:")
        for metric, val in scores.items():
            print(f"  {metric}: {val:.4f}")

    print("\n=== Итоговые результаты ===")
    for exp, scores in results.items():
        print(f"{exp}:")
        for metric, val in scores.items():
            print(f"  {metric}: {val:.4f}")

    import json
    with open("results.json", "w") as f:
        json.dump(results, f, indent=2)

if __name__ == "__main__":
    main()
