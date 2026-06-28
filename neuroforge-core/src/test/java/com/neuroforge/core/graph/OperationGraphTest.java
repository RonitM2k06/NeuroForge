package com.neuroforge.core.graph;

import com.neuroforge.core.api.Operation;
import org.junit.jupiter.api.Test;
import java.util.List;
import static org.junit.jupiter.api.Assertions.*;

class OperationGraphTest {

    static class MockOperation implements Operation {
        private final String name;
        MockOperation(String name) { this.name = name; }
        @Override public com.neuroforge.core.ir.OperationMetadata metadata() { return null; }
        @Override public String name() { return name; }
        @Override public com.neuroforge.core.api.Tensor[] inputs() { return new com.neuroforge.core.api.Tensor[0]; }
    }

    @Test
    void testGraphConstructionAndValidation() {
        GraphBuilder builder = new GraphBuilder("TestGraph");
        
        GraphNode n1 = builder.addNode(new MockOperation("ADD"));
        GraphNode n2 = builder.addNode(new MockOperation("MUL"));
        builder.addEdge(n1, n2, "forward");
        
        OperationGraph graph = builder.build();
        
        assertEquals(2, graph.nodes().size());
        assertEquals(1, graph.edges().size());
        assertEquals(1, graph.roots().size());
        assertEquals(n1, graph.roots().get(0));
        assertEquals(1, graph.leaves().size());
        assertEquals(n2, graph.leaves().get(0));
    }

    @Test
    void testCycleDetectionThrowsException() {
        GraphBuilder builder = new GraphBuilder("CycleGraph");
        
        GraphNode n1 = builder.addNode(new MockOperation("OP1"));
        GraphNode n2 = builder.addNode(new MockOperation("OP2"));
        
        builder.addEdge(n1, n2, "edge1");
        builder.addEdge(n2, n1, "backedge"); // Cycle!
        
        assertThrows(IllegalStateException.class, builder::build);
    }

    @Test
    void testTopologicalSort() {
        GraphBuilder builder = new GraphBuilder("TopoGraph");
        GraphNode a = builder.addNode(new MockOperation("A"));
        GraphNode b = builder.addNode(new MockOperation("B"));
        GraphNode c = builder.addNode(new MockOperation("C"));
        
        builder.addEdge(a, c, "e1");
        builder.addEdge(b, c, "e2");
        
        OperationGraph graph = builder.build();
        List<GraphNode> sorted = GraphTraversal.topologicalSort(graph);
        
        assertEquals(3, sorted.size());
        // C must come last
        assertEquals(c, sorted.get(2));
    }

    @Test
    void testStatistics() {
        GraphBuilder builder = new GraphBuilder("StatGraph");
        GraphNode a = builder.addNode(new MockOperation("A"));
        GraphNode b = builder.addNode(new MockOperation("B"));
        builder.addEdge(a, b, "e1");
        
        GraphStatistics stats = GraphStatistics.compute(builder.build());
        assertEquals(2, stats.nodeCount());
        assertEquals(1, stats.edgeCount());
        assertEquals(2, stats.maxDepth());
    }

    @Test
    void testSerialization() {
        GraphBuilder builder = new GraphBuilder("SerialGraph");
        GraphNode a = builder.addNode(new MockOperation("A"));
        OperationGraph graph = builder.build();
        
        String json = GraphSerializer.toJson(graph);
        assertTrue(json.contains("\"name\": \"SerialGraph\""));
        assertTrue(json.contains("\"type\": \"A\""));
    }
}
