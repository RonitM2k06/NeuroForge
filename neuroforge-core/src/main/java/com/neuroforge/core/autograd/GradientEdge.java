package com.neuroforge.core.autograd;
public record GradientEdge(GradientNode node, int inputIndex) {}
