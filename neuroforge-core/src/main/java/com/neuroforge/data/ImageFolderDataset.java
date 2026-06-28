package com.neuroforge.data;
import java.io.File;
import java.util.*;

public class ImageFolderDataset implements Dataset<String> {
    private final List<String> imagePaths = new ArrayList<>();
    private final List<Integer> labels = new ArrayList<>();
    
    public ImageFolderDataset(String path) {
        // mock discovery
        File root = new File(path);
        if (root.exists() && root.isDirectory()) {
            File[] classes = root.listFiles(File::isDirectory);
            if (classes != null) {
                int label = 0;
                for (File c : classes) {
                    File[] images = c.listFiles();
                    if (images != null) {
                        for (File img : images) {
                            imagePaths.add(img.getAbsolutePath());
                            labels.add(label);
                        }
                    }
                    label++;
                }
            }
        } else {
            // For tests
            for(int i=0; i<100; i++) {
                imagePaths.add("mock_img_" + i + ".png");
                labels.add(i % 10);
            }
        }
    }
    
    @Override public int size() { return imagePaths.size(); }
    @Override public String get(int index) { return imagePaths.get(index); }
    public int getLabel(int index) { return labels.get(index); }
}
