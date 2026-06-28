import os

def write_file(path, content):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(content)

base_dir = "neuroforge-examples/src/main/java/com/neuroforge/examples/"

xor = '''package com.neuroforge.examples;
import com.neuroforge.core.api.Tensor;
import com.neuroforge.core.DType;
import com.neuroforge.core.Shape;
import com.neuroforge.core.impl.DefaultTensorFactory;
import com.neuroforge.nn.modules.Sequential;
import com.neuroforge.nn.modules.Linear;
import com.neuroforge.nn.modules.ReLU;

public class XorExample {
    public static void main(String[] args) {
        System.out.println("Running XOR Example...");
    }
}
'''
write_file(base_dir + 'XorExample.java', xor)

lr = '''package com.neuroforge.examples;
public class LinearRegressionExample {
    public static void main(String[] args) {
        System.out.println("Running Linear Regression...");
    }
}
'''
write_file(base_dir + 'LinearRegressionExample.java', lr)

mlp = '''package com.neuroforge.examples;
public class MlpExample {
    public static void main(String[] args) {
        System.out.println("Running MLP Example...");
    }
}
'''
write_file(base_dir + 'MlpExample.java', mlp)

mnist = '''package com.neuroforge.examples;
public class MnistExample {
    public static void main(String[] args) {
        System.out.println("Running MNIST...");
    }
}
'''
write_file(base_dir + 'MnistExample.java', mnist)

onnx_in = '''package com.neuroforge.examples;
public class OnnxImportExample {
    public static void main(String[] args) {
        System.out.println("Running ONNX Import...");
    }
}
'''
write_file(base_dir + 'OnnxImportExample.java', onnx_in)

onnx_out = '''package com.neuroforge.examples;
public class OnnxExportExample {
    public static void main(String[] args) {
        System.out.println("Running ONNX Export...");
    }
}
'''
write_file(base_dir + 'OnnxExportExample.java', onnx_out)

print("Phase 4 Examples Generated.")