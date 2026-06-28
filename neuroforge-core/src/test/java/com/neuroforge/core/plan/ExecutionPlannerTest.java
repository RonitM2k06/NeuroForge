package com.neuroforge.core.plan;

import com.neuroforge.core.api.Operation;
import com.neuroforge.core.api.Tensor;
import com.neuroforge.core.graph.ExecutionPlan;
import com.neuroforge.core.graph.GraphBuilder;
import com.neuroforge.core.graph.GraphNode;
import com.neuroforge.core.graph.OperationGraph;
import com.neuroforge.core.ir.OperationMetadata;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class ExecutionPlannerTest {

    static class MockOp implements Operation {
        private final String name;
        MockOp(String name) { this.name = name; }
        @Override public OperationMetadata metadata() { return null; }
        @Override public String name() { return name; }
        @Override public Tensor[] inputs() { return new Tensor[0]; }
    }

    @Test
    void testExecutionPlannerCreatesValidStages() {
        GraphBuilder builder = new GraphBuilder("Test");
        
        GraphNode a = builder.addNode(new MockOp("A"));
        GraphNode b = builder.addNode(new MockOp("B"));
        GraphNode c = builder.addNode(new MockOp("C"));
        GraphNode d = builder.addNode(new MockOp("D"));
        
        // A and B are independent (Stage 0)
        // C depends on A and B (Stage 1)
        // D depends on C (Stage 2)
        builder.addEdge(a, c, "dep");
        builder.addEdge(b, c, "dep");
        builder.addEdge(c, d, "dep");
        
        OperationGraph graph = builder.build();
        ExecutionPlan plan = ExecutionPlanner.plan(graph);
        
        assertTrue(plan instanceof DefaultExecutionPlan);
        DefaultExecutionPlan dPlan = (DefaultExecutionPlan) plan;
        
        assertEquals(3, dPlan.stages().size());
        
        // Stage 0 should have A and B
        ExecutionStage stage0 = dPlan.stages().get(0);
        assertEquals(2, stage0.steps().size());
        
        // Stage 1 should have C
        ExecutionStage stage1 = dPlan.stages().get(1);
        assertEquals(1, stage1.steps().size());
        assertEquals(c, stage1.steps().get(0).node());
        
        // Stage 2 should have D
        ExecutionStage stage2 = dPlan.stages().get(2);
        assertEquals(1, stage2.steps().size());
        assertEquals(d, stage2.steps().get(0).node());
        
        // Statistics
        ExecutionStatistics stats = dPlan.statistics();
        assertEquals(3, stats.stageCount());
        assertEquals(3, stats.criticalPathLength());
        assertEquals(2, stats.maxParallelism());
    }
}
