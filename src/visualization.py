import csv
import numpy as np
import matplotlib.pyplot as plt
import os
import pandas as pd
import create_dataset

clothing_dict = {
    0: "Top",
    1: "Trouser",
    2: "Pullover",
    3: "Dress",
    4: "Coat",
    5: "Sandal",
    6: "Shirt",
    7: "Sneaker",
    8: "Bag",
    9: "Ankle boot"
}

normal_class = 8
anomalous_classes = [1, 3, 5, 9]
num_anomalies = [25, 25, 25, 25]
def data_visualization(file_path, start, end, num_row):
    matrix_ret = np.zeros((10, num_row))
    try:
        with open(file_path, 'r') as file:
            reader = csv.reader(file)
            rows_to_skip = start - 1  # Sottrai 1 perché gli indici delle righe partono da 0
            for _ in range(rows_to_skip):
                next(reader)  # Salta le righe fino a "start"

            for i, row in enumerate(reader, start):
                if i <= end:
                    matrix_ret[i - start] = np.array(row[:5], dtype=float)  # Aggiungi i valori alla matrice
                if i == end:
                    break
    except FileNotFoundError:
        print("File non trovato")
    except Exception as e:
        print("Si è verificato un errore:", e)
    return matrix_ret


def plot_loss(file_path, num):
    output_folder = f'plot_loss_v2_{num}'  # Cartella in cui verranno salvati i grafici

    # Crea la cartella se non esiste
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    # Carica l'array di array da file
    loaded_array = np.load(file_path, allow_pickle=True)
    losses_pos = loaded_array[0]

    losses_neg = loaded_array[1]
    selected_values = losses_neg[::15]

    # Inverti il segno dei valori in selected_values
    selected_values = [-val for val in selected_values]

    # Crea l'array di ascisse incrementali a partire da 1
    x_values_pos = np.arange(1, len(losses_pos) + 1)
    x_values_neg = np.arange(1, len(selected_values) + 1)

    # Crea il grafico
    plt.plot(x_values_pos, losses_pos, marker='.', linestyle='-', color='r', label='loss_positive_train')
    plt.xlabel('Epoche')
    plt.ylabel('Valore loss')
    plt.title('Andamento loss_positive_train')
    plt.grid(True)
    plt.legend()

    # Costruisci il percorso completo per il file di output
    output_file = os.path.join(output_folder, f'loss_positive_{num}.png')

    # Salva il grafico come immagine PNG
    plt.savefig(output_file)
    plt.close()

    # Crea il grafico
    plt.plot(x_values_neg, selected_values, marker='.', linestyle='-', color='b', label='loss_negative_train')
    plt.xlabel('Epoche')
    plt.ylabel('Valore loss')
    plt.title('Andamento loss_negative_train')
    plt.grid(True)
    plt.legend()

    # Costruisci il percorso completo per il file di output
    output_file = os.path.join(output_folder, f'loss_negative_{num}.png')

    # Salva il grafico come immagine PNG
    plt.savefig(output_file)
    plt.close()

    # Crea il grafico sovrapposto
    plt.plot(x_values_pos, losses_pos, marker='.', linestyle='-', color='r', label='loss_positive_train')
    plt.plot(x_values_neg, selected_values, marker='.', linestyle='-', color='b', label='loss_negative_train')
    plt.xlabel('Epoche')
    plt.ylabel('Valore loss')
    plt.title('Andamento loss_positive_train e loss_negative_train sovrapposti')
    plt.grid(True)
    plt.legend()

    # Costruisci il percorso completo per il file di output
    output_file = os.path.join(output_folder, f'loss_combined_{num}.png')

    # Salva il grafico combinato come immagine PNG
    plt.savefig(output_file)
    plt.close()

def plot_matrix_rows_v3(matrix, num):
    x_values = np.linspace(0, len(matrix[0]) - 1, len(matrix[0]))
    x_labels = ['10', '50', '100', '500']  # Etichette dell'asse x
    output_folder = f'plot_auc_std_lat_{num}'  # Cartella in cui verranno salvati i grafici

    # Crea la cartella se non esiste
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    individual_plots = []  # Lista per salvare i dati dei grafici individuali

    for i, row in enumerate(matrix):
        # Se la riga contiene solo zeri, salta
        if np.all(row == 0):
            continue

        plt.figure()  # Crea una nuova figura per ogni riga

        # Crea il grafico di linea
        plt.plot(x_values, row, marker='.', linestyle='-', label='Dati originali')

        plt.xlabel('Dimensione Spazio Latente')
        plt.ylabel('Valore AUC')
        plt.title(f'Anomalia {clothing_dict[i]}')
        plt.grid(True)
        plt.legend()

        # Imposta lo spazio tra i valori delle ascisse e le etichette desiderate
        plt.xticks(x_values, x_labels)

        # Costruisci il percorso completo per il file di output
        output_file = os.path.join(output_folder, f'plot_anomalia_{clothing_dict[i]}.png')

        # Salva il grafico come immagine PNG
        plt.savefig(output_file)
        plt.close()  # Chiudi la figura dopo averla salvata

        # Aggiungi i dati del grafico attuale alla lista
        individual_plots.append(row)

    # Calcola la media e la deviazione standard dei grafici individuali
    mean_plot = np.mean(individual_plots, axis=0)
    std_plot = np.std(individual_plots, axis=0)

    # Crea un nuovo grafico con media e deviazione standard
    plt.figure()
    plt.plot(x_values, mean_plot, marker='.', linestyle='-', color='b', label='Media')
    plt.fill_between(x_values, mean_plot - std_plot, mean_plot + std_plot, color='gray', alpha=0.3, hatch='///', label='Banda di errore')
    plt.xlabel('Dimensione Spazio Latente')
    plt.ylabel('Valore AUC')
    plt.title(f'Classe Normale {clothing_dict[num]}')
    plt.grid(True)
    plt.legend()
    plt.xticks(x_values, x_labels)

    # Costruisci il percorso completo per il file di output
    output_file = os.path.join(output_folder, f'plot_media_deviazione_std.png')

    # Salva il grafico come immagine PNG
    plt.savefig(output_file)
    plt.close()


def find_images(decoded_imgs, decoded_imgs_1, x_training, y_training, x_test, y_test):
    ### BLOCCO 1 ###

    train_class_8_indices = np.where(y_training == 0)[0]
    train_class_8_original = x_training[train_class_8_indices]
    train_class_8_reconstructed = decoded_imgs_1[train_class_8_indices]

    ### BLOCCO 2 ###

    train_anomalous_indices = np.where(y_training == 1)[0]
    train_anomalous_original = x_training[train_anomalous_indices]
    train_anomalous_reconstructed = decoded_imgs_1[train_anomalous_indices]

    ### BLOCCO 3 ###

    test_class_8_indices = np.where(y_test == 0)[0]
    test_class_8_original = x_test[test_class_8_indices]
    test_class_8_reconstructed = decoded_imgs[test_class_8_indices]

    ### BLOCCO 4 ###

    test_anomalous_indices = np.where(y_test == 1)[0]
    test_anomalous_original = x_test[test_anomalous_indices]
    test_anomalous_reconstructed = decoded_imgs[test_anomalous_indices]

    return train_class_8_original, train_class_8_reconstructed, \
        train_anomalous_original, train_anomalous_reconstructed, \
        test_class_8_original, test_class_8_reconstructed, \
        test_anomalous_original, test_anomalous_reconstructed

def plot_original_and_reconstructed_images(original_images, reconstructed_images, num_samples, seed, title):
    if seed is not None:
        np.random.seed(seed)  # Imposta il seed del generatore casuale

    output_folder = f'plot_esperimento/{seed}'  # Cartella in cui verranno salvati i grafici

    # Crea la cartella se non esiste
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)


    # Scegli casualmente alcune immagini da visualizzare
    indices = np.random.choice(len(original_images), num_samples, replace=False)

    plt.figure(figsize=(15, 6))
    for i, idx in enumerate(indices):
        # Immagine originale
        plt.subplot(2, num_samples, i + 1)
        plt.imshow(original_images[idx].reshape(28, 28), cmap='gray')
        plt.title("Original")
        plt.axis('off')

        # Immagine ricostruita
        plt.subplot(2, num_samples, i + num_samples + 1)
        plt.imshow(reconstructed_images[idx].reshape(28, 28), cmap='gray')
        plt.title("Reconstructed")
        plt.axis('off')

    plt.tight_layout()
    # Salvataggio delle immagini con nomi univoci
    save_path = os.path.join(output_folder, f'{title}.png')
    plt.savefig(save_path, format='png')
    plt.close()



def esperimento(seed, num_samples):
    x_training, y_training, x_test, y_test = create_dataset.one_vs_many(normal_class, anomalous_classes,
                                                                            num_anomalies, 'mnist', seed=seed)
    decoded_imgs = np.load('decoded_imgs.npy')
    decoded_imgs_1 = np.load( 'decoded_imgs_1.npy')

    train_class_8_original, train_class_8_reconstructed, \
        train_anomalous_original, train_anomalous_reconstructed, \
        test_class_8_original, test_class_8_reconstructed, \
        test_anomalous_original, test_anomalous_reconstructed = find_images(decoded_imgs, decoded_imgs_1,
                                                                                        x_training, y_training,
                                                                                        x_test, y_test)
    seed_plot = 18

    plot_original_and_reconstructed_images(train_class_8_original, train_class_8_reconstructed, num_samples, seed_plot, 'TRAINING SET (normal data)')
    plot_original_and_reconstructed_images(train_anomalous_original, train_anomalous_reconstructed, num_samples, seed_plot, 'TRAINING SET (anomalous data)') # Controllare
    plot_original_and_reconstructed_images(test_class_8_original, test_class_8_reconstructed, num_samples, seed_plot, 'TEST SET (normal data)')
    plot_original_and_reconstructed_images(test_anomalous_original, test_anomalous_reconstructed, num_samples, seed_plot, 'TEST SET (anomalous data)') # Controllare

def saturazione():
    num_classes = 10
    for i in range(num_classes):
        # Definisci i percorsi dei file CSV sorgente
        file_path_source = f'Classe_num_{i}/matrix_list_{i}.csv'
        file_path_source_latent = f'Class_latent_{i}/matrix_list_{i}.csv'

        # Carica i file CSV sorgenti in due DataFrame separati senza intestazioni di colonne
        df_source = pd.read_csv(file_path_source, header=None)
        df_source_latent = pd.read_csv(file_path_source_latent, header=None)

        # Aggiungi la prima colonna del file sorgente come quarta colonna nel file sorgente_latent
        df_source_latent[3] = df_source.iloc[:, 0]

        # Salva il DataFrame combinato nel nuovo file CSV finale
        file_path_final = f'Combined_{i}.csv'
        df_source_latent.to_csv(file_path_final, header=None, index=False)


def main():
    num_classes = 10
    for i in range(num_classes):
        start = num_classes*i + 1
        end = start + num_classes - 1
        #file_path = f'Class_latent_{i}/matrix_list_{i}.csv'
        file_path = f'Combined_{i}.csv'
        matrix = data_visualization(file_path, start, end, 4) # 5 per anomalie e 4 per spazio latente
        plot_matrix_rows_v3(matrix, i)
        #file_path_loss = f'Classe_num_{i}/losses_{i}.npy'
        #plot_loss(file_path_loss, i)


def main_esp():
    seed = 35
    num_samples = 10
    esperimento(seed, num_samples)


if __name__ == "__main__":
    main()

