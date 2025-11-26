import tensorflow as tf
from tensorflow.keras import layers, Model


def gated_context(context_self, context_other, name):
    """
    Learns how much of other-context to accept.
    Produces:
        gate * context_other + (1 - gate) * context_self
    """
    concat = layers.Concatenate(name=f"{name}_gate_concat")([context_self, context_other])
    gate = layers.Dense(context_self.shape[-1], activation="sigmoid", name=f"{name}_gate")(concat)
    return layers.Add(name=f"{name}_gated")([
        layers.Multiply()([gate, context_other]),
        layers.Multiply()([1 - gate, context_self])
    ])


def build_dualpath_model(
    ratio_dim,
    abs_dim,
    context_dim=6,        # slightly larger context
    hidden_dim=12,        # stable size
    final_hidden=16,      # final fusion depth
    two_way=True
):

    # =====================================================
    # Inputs
    # =====================================================
    ratio_input = layers.Input(shape=(ratio_dim,), name="ratio_input")
    abs_input   = layers.Input(shape=(abs_dim,), name="abs_input")


    # =====================================================
    # PATH A — Ratio Path (stable depth)
    # =====================================================
    A = layers.Dense(hidden_dim, activation='relu')(ratio_input)
    A = layers.Dense(hidden_dim, activation='relu')(A)
    context_A0 = layers.Dense(context_dim, activation='relu', name="context_ratio_base")(A)


    # =====================================================
    # PATH B — Absolute Path (stable depth)
    # =====================================================
    B = layers.Dense(hidden_dim, activation='relu')(abs_input)
    B = layers.Dense(hidden_dim, activation='relu')(B)
    context_B0 = layers.Dense(context_dim, activation='relu', name="context_abs_base")(B)


    # =====================================================
    # BI-DIRECTIONAL CONTEXT (GATED)
    # =====================================================
    if two_way:
        # Allow ratio path to learn from absolute path’s context
        context_A = gated_context(context_A0, context_B0, name="ratio_context")

        # Allow absolute path to learn from ratio path’s context
        context_B = gated_context(context_B0, context_A0, name="abs_context")

    else:
        context_A = context_A0
        context_B = context_B0


    # =====================================================
    # Final Fusion Head (deep)
    # =====================================================
    fused = layers.Concatenate(name="fusion")([context_A, context_B])

    x = layers.Dense(final_hidden, activation='relu')(fused)
    x = layers.Dense(final_hidden//2, activation='relu')(x)
    out = layers.Dense(1, activation='sigmoid')(x)


    model = Model(inputs=[ratio_input, abs_input], outputs=out)
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

    return model
