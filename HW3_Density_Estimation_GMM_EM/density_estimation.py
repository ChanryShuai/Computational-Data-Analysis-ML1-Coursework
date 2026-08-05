import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

class DensityEstimation:
    def __init__(self):
        '''
        Initialize and load data.
        '''
        self.data = pd.read_csv('data/n90pol.csv')
        self.amygdala = self.data['amygdala'].values
        self.acc = self.data['acc'].values
        
        print(f"Loaded dataset with {len(self.data)} samples")
        print(f"Amygdala range: [{self.amygdala.min():.4f}, {self.amygdala.max():.4f}]")
        print(f"Amygdala - Mean: {np.mean(self.amygdala):.6f}, Std: {np.std(self.amygdala):.6f}")
        print(f"ACC range: [{self.acc.min():.4f}, {self.acc.max():.4f}]")
        print(f"ACC - Mean: {np.mean(self.acc):.6f}, Std: {np.std(self.acc):.6f}")

    def histogram(self, data, bins=15, dimension=1, show_plot=True, variable="data"):
        '''
            Perform histogram-based density estimation.
            
            Parameters:
            -----------
            data : Input data (1D array or 2D array for 2D histogram)
            bins : int - default=15 - Number of bins for the histogram
            dimension : 1 for 1D, 2 for 2D  
            show_plot : bool - Whether to display the plot immediately
            variable : str - feature of the data

            Returns:
            --------
            dict : Dictionary containing histogram results
        '''  

        if dimension == 1:
            data = np.asarray(data).flatten()
            
            # Calculate histogram - using numpy's histogram()
            counts, bin_edges = np.histogram(data, bins=bins, density=True)
            
            # Vectorized operations for bin centers and width
            bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
            bin_width = bin_edges[1] - bin_edges[0]
            
            # Store results
            histogram = {
                'counts': counts,
                'bin_edges': bin_edges,
                'bin_centers': bin_centers,
                'bin_width': bin_width,
                'n_bins': len(counts)
            }
            
            # Create 1D plot
            if show_plot:
                plt.figure(figsize=(10, 6))
                plt.hist(data, bins=bin_edges, density=True, alpha=0.7, color='skyblue', edgecolor='black', linewidth=0.5)
                plt.title(f'1D Histogram Density Estimation (bins={bins}) of {variable}')
                plt.xlabel(variable)
                plt.ylabel('Density')  
                plt.show(block=False)
                
        elif dimension == 2:
            
            x, y = data[:, 0], data[:, 1]
            
            # Calculate 2D histogram - again using numpy's histogram2d() 
            counts, x_edges, y_edges = np.histogram2d(x, y, bins=bins, density=True)
            
            histogram = {
                'counts': counts,
                'x_edges': x_edges,
                'y_edges': y_edges,
                'x_centers': 0.5 * (x_edges[:-1] + x_edges[1:]),
                'y_centers': 0.5 * (y_edges[:-1] + y_edges[1:]),
                'n_bins': (len(x_edges)-1, len(y_edges)-1)
            }
            
            # Create 2D plot
            if show_plot:
                plt.figure(figsize=(10, 8))
                X, Y = np.meshgrid(histogram['x_centers'], histogram['y_centers'])
                plt.contourf(X, Y, counts.T, levels=20, alpha=0.8, cmap='viridis')
                plt.colorbar(label='Density')
                plt.title(f'2D Histogram Density Estimation (bins={bins})')
                plt.xlabel('X')
                plt.ylabel('Y')
                plt.tight_layout()
                plt.show(block=False)
                
        return histogram

    def KDE(self, data, kernel_width=None, dimension=1, show_plot=True, variable="Value"):
        '''
            Perform Kernel Density Estimation (KDE).

            Parameters:
            -----------
            data : Input data (1D array or 2D array for 2D KDE)
            kernel_width : float or None - Bandwidth for the kernel. If None, use Scott's rule.
            dimension : 1 for 1D, 2 for 2D
            show_plot : bool - Whether to display the plot immediately
            variable : str - feature of data

            Returns:
            --------
            dict : Dictionary containing KDE results
        '''
        
        if dimension == 1:
            data = np.asarray(data).flatten()
            
            # Fitting Gaussian KDE model - using the function scipy.stats - gaussian_kde(), which can automatically select bandwidth
            # the kernel width is controlled by the 'bw_method' parameter
            # None (default): Uses Scott's rule
            # 'scott': Scott's rule explicitly
            # 'silverman': Silverman's rule
            kde = gaussian_kde(data, bw_method=kernel_width)
            
            # Define evaluation points
            x_min, x_max = data.min(), data.max()
            # Array of 1000 points to evaluate the density
            eval_points = np.linspace(x_min, x_max, 1000) 
            # Evaluate KDE on all eval_points
            kde_vals = kde(eval_points)
            
            # Store results
            kde_result = {
                'eval_points': eval_points,
                'kde_values': kde_vals,
                'bandwidth': kde.factor * data.std(ddof=1)  # Actual bandwidth used
            }
            
            # 1D Plotting
            if show_plot:
                plt.figure(figsize=(10, 6))
                plt.plot(eval_points, kde_vals, color='orange', lw=2)
                plt.title(f'1D KDE of {variable}, bw={kde_result["bandwidth"]:.4f}')
                plt.xlabel(variable)
                plt.ylabel('Density')
                plt.grid(True, alpha=0.3)
                plt.show(block=False)
                
        elif dimension == 2: 
      
            data = np.asarray(data)
            # Fit Gaussian KDE 2D model - using the function scipy.stats - gaussian_kde(), which can take in 2D data 
            kde = gaussian_kde(data.T, bw_method=kernel_width)
            
            # Create evaluation slices
            x_min, x_max = data[:, 0].min(), data[:, 0].max()
            y_min, y_max = data[:, 1].min(), data[:, 1].max()
            # Create 2D arrays of grid points 100x100 = 10000 total points
            xx, yy = np.mgrid[x_min:x_max:100j, y_min:y_max:100j]
            # Flatten grid into (x,y) coordinates
                # ravel() converts 100×100 → 10000 points for each coordinate
                # vstack() stacks to create (2, 10000) array
            eval_points_2D = np.vstack([xx.ravel(), yy.ravel()])
            # Evaluate KDE on all grid points
            kde_vals = kde(eval_points_2D).reshape(xx.shape)

            kde_result = {
                'x': xx,
                'y': yy,
                'kde_values': kde_vals,
                'bandwidth': kde.factor
            }
            
            # 2D Plotting
            if show_plot:
                plt.figure(figsize=(10, 8))
                # Create filled contour plot for 2D density visualization  
                    # levels=20: 20 density levels/bands 
                    # cmap: Color mapping
                plt.contourf(xx, yy, kde_vals, levels=20, alpha=0.8, cmap='viridis')
                plt.colorbar(label='Density')
                plt.scatter(data[:, 0], data[:, 1], c='red', s=10, alpha=0.6)
                plt.title(f'2D KDE, bw={kde_result["bandwidth"]:.4f}')
                plt.xlabel('X')
                plt.ylabel('Y')
                plt.show(block=False)
        
        return kde_result

    def conditional_distribution(self, var, orientation, show_plot=True):
        '''
        Computing conditional distributions on political orientation using KDE.
    
        Parameters:
        -----------
        var : str - 'amygdala' or 'acc'
        orientation : int - (2, 3, 4, 5)
        
        Returns:
        --------
        dict : Dictionary containing conditional KDE results and sample mean
        '''
        # Filter data based on political orientation condition
        or_data = self.data['orientation'].values
        mask = or_data == orientation

        if var == 'amygdala':
            condition_data = self.amygdala[mask] 
        elif var == 'acc':
            condition_data = self.acc[mask] 
        
        # Calculate conditional sample mean
        condition_mean = np.mean(condition_data)

        # Compute KDE on sample data: using the existing KDE() above
        condition_KDE = self.KDE(condition_data, dimension=1, show_plot=show_plot, variable=f"{var} | orientation = {orientation}")

        # Add conditional mean to results
        condition_KDE['conditional_mean'] = condition_mean
        condition_KDE['n_samples'] = len(condition_data)

        return condition_KDE

    def condition_dist_analysis(self):
        '''
        Analyze conditional distributions 
        '''
        print("\n" + "="*70)
        print("Conditional Distribution Analysis")
        
        # Orientation - c's  
        orientations = [2, 3, 4, 5]
        variables = ['amygdala', 'acc']
         
        results = {}
        
        for var in variables:
            results[var] = {}
            print(f"\n--- Conditional distributions for {var.upper()} ---")
            
            for c in orientations:
                print(f"\nAnalyzing {var} | orientation = {c}:")
                kde_result = self.conditional_distribution(var, c, show_plot=True)
                results[var][c] = kde_result['conditional_mean']
                print(f"Conditional sample mean: {kde_result['conditional_mean']:.6f}")
                print(f"Sample size: {kde_result['n_samples']}")
        
        # Conditional sample mean table
        print("\n" + "="*50)
        print("CONDITIONAL SAMPLE MEAN TABLE") 
        print(f"{'Variable':<10} | {'c=2':<12} | {'c=3':<12} | {'c=4':<12} | {'c=5':<12}")
        print("-" * 65)
        
        for var in variables:
            row = f"{var:<10} |"
            for c in orientations:
                row += f" {results[var][c]:<11.6f} |"
            print(row)
        
        return results

    def joint_conditional_distribution(self, orientation, show_plot=True):
        '''
        Estimate conditional JOINT distribution of (amygdala, acc) given orientation, using 2D KDE.
        
        Parameters:
        -----------
        orientation : int - (2, 3, 4, 5)
        
        Returns:
        --------
        dict : Dictionary containing 2D KDE results for the joint distribution
        '''
        # Filter data based on political orientation
        or_data = self.data['orientation'].values
        mask = or_data == orientation
        
        # Get filtered amygdala and ACC data
        amyg_conditioned = self.amygdala[mask]
        acc_conditioned = self.acc[mask]
        
        # Combine into 2D data for joint distribution
        joint_data = np.column_stack([amyg_conditioned, acc_conditioned])
         
        # Perform 2D KDE on joint data
        kde_result = self.KDE(joint_data, dimension=2, show_plot=show_plot, variable=f"(amygdala, acc) | orientation = {orientation}")
        
        # Update plot labels for joint distribution
        if show_plot:
            plt.xlabel('Amygdala')
            plt.ylabel('ACC')
            plt.title(f'Conditional Joint Distribution: (Amygdala, ACC) | orientation = {orientation}')
        
        kde_result['n_samples'] = len(joint_data)
        return kde_result

    def joint_conditional_distribution_analysis(self):
        '''
        Analyze conditional joint distributions
        '''
        print("\n" + "="*70)
        print("Conditional Joint Distribution Analysis")
        
        orientations = [2, 3, 4, 5]
        results = {}
        
        for c in orientations: 
            kde_result = self.joint_conditional_distribution(orientation=c, show_plot=True)
            results[c] = kde_result 
        
        return results

if __name__ == "__main__":
    # Initialize the density estimation class
    DE = DensityEstimation()
    
    # ======================================
    # 1D Analysis
    
    # Histogram
    print("\n1D Histogram for Amygdala...")
    amyg_hist = DE.histogram(DE.amygdala, bins=12, dimension=1, variable="Amygdala")
    print("\n1D Histogram for ACC...")
    acc_hist = DE.histogram(DE.acc, bins=12, dimension=1, variable="ACC")

    # KDE
    # kernel_width:
        # None (default): Uses Scott's rule
        # 'scott': Scott's rule 
        # 'silverman': Silverman's rule
    print("\n1D KDE for Amygdala...")
    amyg_kde = DE.KDE(DE.amygdala, dimension=1, variable="Amygdala")

    print("\n1D KDE for ACC...")
    acc_kde = DE.KDE(DE.acc, dimension=1, variable="ACC")
    

    # ======================================
    # 2D Analysis 
    
    # Combine amygdala and ACC for 2D analysis
    data_2D = np.column_stack([DE.amygdala, DE.acc])

    print("\n2D Histogram...")
    hist_2d = DE.histogram(data_2D, bins=15, dimension=2)
   
    print("\n2D KDE...")
    kde_2d = DE.KDE(data_2D, dimension=2)

    # Print summary statistics
    print("\nSummary Statistics:")
    print("" * 40)
   
    print(f"\n1D KDE Bandwidths:")
    print(f"Amygdala: {amyg_kde['bandwidth']:.6f}")
    print(f"ACC: {acc_kde['bandwidth']:.6f}")
   
    # ======================================
    # Conditional Distribution Analysis
    conditional_dist = DE.condition_dist_analysis() 
    

    # ======================================
    # Joint Conditional Distribution Analysis
    joint_conditional_dist = DE.joint_conditional_distribution_analysis()

    # issue with plot not closing
    print("\nPress Enter to close plots and exit...")
    input()
    plt.close('all')