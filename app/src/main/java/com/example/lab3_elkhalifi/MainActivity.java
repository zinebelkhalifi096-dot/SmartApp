package com.example.lab3_elkhalifi;

import android.Manifest;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.graphics.Bitmap;
import android.net.Uri;
import android.os.Bundle;
import android.provider.MediaStore;
import android.widget.Button;
import android.widget.ImageView;
import android.widget.TextView;
import android.widget.Toast;

import androidx.activity.result.ActivityResultLauncher;
import androidx.activity.result.contract.ActivityResultContracts;
import androidx.appcompat.app.AppCompatActivity;
import androidx.core.app.ActivityCompat;
import androidx.core.content.ContextCompat;

import org.tensorflow.lite.DataType;
import org.tensorflow.lite.support.common.FileUtil;
import org.tensorflow.lite.support.common.ops.NormalizeOp;
import org.tensorflow.lite.support.image.ImageProcessor;
import org.tensorflow.lite.support.image.TensorImage;
import org.tensorflow.lite.support.image.ops.ResizeOp;
import org.tensorflow.lite.support.label.TensorLabel;
import org.tensorflow.lite.support.model.Model;
import org.tensorflow.lite.support.tensorbuffer.TensorBuffer;

import java.io.IOException;
import java.util.List;
import java.util.Locale;
import java.util.Map;

public class MainActivity extends AppCompatActivity {

    // =====================================================================
    // ÉTAPE 1 : DÉCLARATION DES VARIABLES
    // =====================================================================

    private ImageView imageView;  // Affiche l'image sélectionnée
    private TextView  resultText; // Affiche le résultat de la classification

    private ActivityResultLauncher<Intent> cameraLauncher;  // Gère le retour de la caméra
    private ActivityResultLauncher<Intent> galleryLauncher; // Gère le retour de la galerie

    private static final int CAMERA_PERMISSION_CODE = 100; // Code de la demande permission caméra

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_main);

        // =====================================================================
        // ÉTAPE 2 : RÉCUPÉRATION DES IDs (liaison avec les vues XML)
        // =====================================================================

        imageView  = findViewById(R.id.imageView);    // Zone d'affichage de l'image
        resultText = findViewById(R.id.result);       // Zone d'affichage du résultat
        Button btnCamera  = findViewById(R.id.buttonCamera);  // Bouton ouvrir caméra
        Button btnGallery = findViewById(R.id.buttonGallery); // Bouton ouvrir galerie

        // =====================================================================
        // ÉTAPE 3 : ASSOCIATION DES LISTENERS
        // =====================================================================

        // Launcher Caméra : reçoit la photo prise et lance la classification
        cameraLauncher = registerForActivityResult(
                new ActivityResultContracts.StartActivityForResult(),
                result -> {
                    if (result.getResultCode() == RESULT_OK
                            && result.getData() != null
                            && result.getData().getExtras() != null) {
                        Bitmap bitmap = (Bitmap) result.getData().getExtras().get("data"); // Récupère la photo
                        if (bitmap != null) {
                            imageView.setImageBitmap(bitmap); // Affiche la photo
                            classifyImage(bitmap);            // Lance la classification
                        } else {
                            Toast.makeText(this, "Erreur : image nulle", Toast.LENGTH_SHORT).show();
                        }
                    }
                }
        );

        // Launcher Galerie : reçoit l'image choisie et lance la classification
        galleryLauncher = registerForActivityResult(
                new ActivityResultContracts.StartActivityForResult(),
                result -> {
                    if (result.getResultCode() == RESULT_OK && result.getData() != null) {
                        Uri uri = result.getData().getData(); // Récupère l'URI de l'image
                        try {
                            Bitmap bitmap = MediaStore.Images.Media.getBitmap(
                                    this.getContentResolver(), uri); // Convertit l'URI en Bitmap
                            imageView.setImageBitmap(bitmap); // Affiche l'image
                            classifyImage(bitmap);            // Lance la classification
                        } catch (IOException e) {
                            Toast.makeText(this, "Erreur chargement image : "
                                    + e.getMessage(), Toast.LENGTH_SHORT).show();
                        }
                    }
                }
        );

        // Clic sur Caméra → vérifie la permission avant d'ouvrir
        btnCamera.setOnClickListener(v -> {
            if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
                    == PackageManager.PERMISSION_GRANTED) {
                ouvrirCamera(); // Permission déjà accordée → ouvre directement
            } else {
                ActivityCompat.requestPermissions(this,
                        new String[]{Manifest.permission.CAMERA},
                        CAMERA_PERMISSION_CODE); // Demande la permission
            }
        });

        // Clic sur Galerie → ouvre directement la galerie
        btnGallery.setOnClickListener(v -> {
            Intent intent = new Intent(Intent.ACTION_PICK,
                    MediaStore.Images.Media.EXTERNAL_CONTENT_URI);
            galleryLauncher.launch(intent);
        });
    }

    // Ouvre l'application caméra
    private void ouvrirCamera() {
        Intent intent = new Intent(MediaStore.ACTION_IMAGE_CAPTURE);
        if (intent.resolveActivity(getPackageManager()) != null) {
            cameraLauncher.launch(intent); // Caméra disponible → ouvre
        } else {
            Toast.makeText(this, "Aucune application caméra trouvée", Toast.LENGTH_SHORT).show();
        }
    }

    // Résultat de la demande de permission caméra
    @Override
    public void onRequestPermissionsResult(int requestCode,
                                           String[] permissions,
                                           int[] grantResults) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults);
        if (requestCode == CAMERA_PERMISSION_CODE) {
            if (grantResults.length > 0
                    && grantResults[0] == PackageManager.PERMISSION_GRANTED) {
                ouvrirCamera(); // Permission accordée → ouvre la caméra
            } else {
                Toast.makeText(this, "Permission caméra refusée", Toast.LENGTH_SHORT).show();
            }
        }
    }

    // =====================================================================
    // ÉTAPE 4 : TRAITEMENT — Classification de l'image avec TensorFlow Lite
    // =====================================================================

    private void classifyImage(Bitmap bitmap) {
        try {
            int imageSize = 224; // Taille requise par le modèle IA

            // Charge le modèle TensorFlow Lite depuis les assets
            Model model = Model.createModel(this, "model_unquant.tflite");

            // Prépare l'image pour le modèle
            TensorImage tensorImage = new TensorImage(DataType.FLOAT32);
            tensorImage.load(bitmap);

            // Redimensionne et normalise l'image (requis par le modèle)
            ImageProcessor imageProcessor = new ImageProcessor.Builder()
                    .add(new ResizeOp(imageSize, imageSize, ResizeOp.ResizeMethod.BILINEAR)) // Redimensionne à 224x224
                    .add(new NormalizeOp(0.0f, 255.0f))  // Normalise les pixels entre 0 et 1
                    .build();
            tensorImage = imageProcessor.process(tensorImage);

            // Crée le buffer de sortie : 1 image, 3 catégories possibles
            TensorBuffer outputBuffer = TensorBuffer.createFixedSize(
                    new int[]{1, 3}, DataType.FLOAT32);

            // Lance la prédiction du modèle
            Object[] inputs  = {tensorImage.getBuffer()};
            Map<Integer, Object> outputs = Map.of(0, outputBuffer.getBuffer());
            model.run(inputs, outputs);

            // Charge les labels depuis le fichier texte
            List<String> labels = FileUtil.loadLabels(this, "labels.txt");

            // Associe chaque label à son score de confiance
            TensorLabel tensorLabel = new TensorLabel(labels, outputBuffer);
            Map<String, Float> floatMap = tensorLabel.getMapWithFloatValue();

            // Trouve le label avec le score le plus élevé
            String bestLabel = "";
            float  maxScore  = -1;
            for (Map.Entry<String, Float> entry : floatMap.entrySet()) {
                if (entry.getValue() > maxScore) {
                    maxScore  = entry.getValue();
                    bestLabel = entry.getKey(); // Meilleure catégorie trouvée
                }
            }

            // Affiche le résultat : label + pourcentage de confiance
            resultText.setText(String.format(Locale.getDefault(),
                    "%s : %.1f%%", bestLabel, maxScore * 100));

            model.close(); // Libère la mémoire du modèle

        } catch (IOException e) {
            Toast.makeText(this, "Erreur modèle : " + e.getMessage(),
                    Toast.LENGTH_LONG).show();
        }
    }
}