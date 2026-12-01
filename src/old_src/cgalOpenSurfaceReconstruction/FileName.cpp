#include <iostream>
#include <fstream>
#include <vector>
#include <array>
#include <iterator> // For std::back_inserter

// CGAL includes
#include <CGAL/Exact_predicates_inexact_constructions_kernel.h>
#include <CGAL/Point_3.h>
#include <CGAL/Advancing_front_surface_reconstruction.h>
#include<CGAL/Scale_space_surface_reconstruction_3.h>
#include<CGAL/Scale_space_reconstruction_3/Advancing_front_mesher.h>
#include <CGAL/Scale_space_reconstruction_3/Jet_smoother.h>
#include<CGAL/Surface_mesh.h>
#include<CGAl/IO/OFF.h>
#include <CGAL/polygon_mesh_processing.h>  // Includes all PMP headers [5]


#include "happly.h"

typedef CGAL::Exact_predicates_inexact_constructions_kernel Kernel;
typedef Kernel::Point_3 Point_3;
typedef std::array<std::size_t, 3> Facet; // A facet is defined by 3 vertex indices
// Define reconstruction, smoother, and mesher types
typedef CGAL::Scale_space_surface_reconstruction_3<Kernel> Reconstruction;
typedef CGAL::Scale_space_reconstruction_3::Jet_smoother<Kernel> Smoother;
typedef CGAL::Scale_space_reconstruction_3::Advancing_front_mesher<Kernel> Mesher;

// Define Surface_mesh for output
typedef CGAL::Surface_mesh<Point_3> Mesh;

int main(int argc, char *argv[]) {


	if (argc < 2) {
		std::cerr << "Usage: " << argv[0] << " <input.ply>" << std::endl;
		return 1;
	}

    std::string inputFileName = argv[1];
    std::string dir = "clusterMesh/";

    // --- Read point cloud using happly ---
	std::cout << "Reading point cloud from: " << inputFileName << std::endl;
    happly::PLYData plyIn(argv[1]); // Use constructor to read file directly
    std::vector<std::array<double, 3>> vPos = plyIn.getVertexPositions();
    
    //points in CGAL format       
    std::vector<Point_3> points;
    points.reserve(vPos.size());
    for (size_t i = 0; i < vPos.size(); ++i) {
        points.push_back(Point_3(vPos[i][0], vPos[i][1], vPos[i][2]));
    }

    std::cout << "Read " << points.size() << " points." << std::endl;

    if (points.empty()) {
        std::cerr << "No points loaded from the input file." << std::endl;
        return 1;
    }

    // --- Perform Advancing Front Surface Reconstruction ---
    std::cout << "Performing Advancing Front Surface Reconstruction..." << std::endl;

    std::vector<Facet> facets;

    CGAL::advancing_front_surface_reconstruction(
        points.begin(), points.end(),
        std::back_inserter(facets),
		1.0, // radius_ratio_bound
		0.38 // beta
    );
	
    //FILENAME
    std::string filename = dir + inputFileName + "AdvancingFrontOutput.ply";
    happly::PLYData plyOut;

    //Writing advancing front output
    if (facets.size() == 0) {
        plyOut.addVertexPositions(vPos);
        plyOut.write(filename, happly::DataFormat::ASCII);
		std::cout << "No facets generated. Only vertex positions written to: " << filename << std::endl;
    }
    else {

    std::vector<std::vector<size_t>> meshFaceIndices;
    std::cout << "Reconstructed " << facets.size() << " facets." << std::endl;
    
    for (const auto& facet : facets) {
        //std::cout << facet[0] << " " << facet[1] << " " << facet[2] << std::endl;
		meshFaceIndices.push_back({ static_cast<size_t>(facet[0]), static_cast<size_t>(facet[1]), static_cast<size_t>(facet[2]) });
    }

    plyOut.addVertexPositions(vPos);
    plyOut.addFaceIndices(meshFaceIndices);
	
	plyOut.write(filename, happly::DataFormat::ASCII);
	std::cout << "Reconstructed surface written to: " << filename << std::endl;

    }



	std::cout << "Starting scale space surface reconstruction..." << std::endl;

    // Create reconstruction object
    Reconstruction reconstruct(points.begin(), points.end());

    double max_facet_size = 4/*10*/; // Adjust based on point cloud density and epsilon
    Mesher mesher(max_facet_size);

    std::cout << "Reconstructing surface with Advancing Front Mesher..." << std::endl;
    reconstruct.reconstruct_surface(mesher);

    std::cout << "Reconstruction generated " << reconstruct.number_of_facets() << " facets." << std::endl;

    //FILENAME
    std::string filenameSF = dir + inputFileName + "ScaleFaceOutput.ply";
    happly::PLYData plyOutScaleSpace;
    /*std::vector<Point_3> current_scale_points;
    for (Point_3 p : reconstruct.points()) {
        current_scale_points.push_back(p);
    }
    std::vector<std::array<double, 3>> vPosScaleSpace;
    for (const auto& point : current_scale_points) {
        vPosScaleSpace.push_back({ point.x(), point.y(), point.z() });
    }*/
    
    if (reconstruct.number_of_facets() == 0) {
        std::cerr << "Scale-space reconstruction failed to generate facets." << std::endl;
        plyOutScaleSpace.addVertexPositions(vPos);
		std::cout << "No facets generated. Only vertex positions written to: " << filenameSF << std::endl;
        plyOutScaleSpace.write(filenameSF, happly::DataFormat::ASCII);
    }
    else {
        std::vector<std::array<std::size_t, 3>> current_scale_facets;
        for (const auto& facet_indices : reconstruct.facets()) {
            current_scale_facets.push_back(facet_indices);
        }
        std::vector<std::vector<size_t>> meshFaceIndicesScaleSpace;
        std::cout << "Reconstructed " << current_scale_facets.size() << " facets." << std::endl;
        for (const auto& facet : current_scale_facets) {
            //std::cout << facet[0] << " " << facet[1] << " " << facet[2] << std::endl;
            meshFaceIndicesScaleSpace.push_back({ static_cast<size_t>(facet[0]), static_cast<size_t>(facet[1]), static_cast<size_t>(facet[2]) });
        }
        plyOutScaleSpace.addVertexPositions(vPos);
        plyOutScaleSpace.addFaceIndices(meshFaceIndicesScaleSpace);
        plyOutScaleSpace.write(filenameSF, happly::DataFormat::ASCII);
        std::cout << "Reconstructed surface written to: " << filenameSF << std::endl;
    }

   
    
 

    

    return 0;
}
